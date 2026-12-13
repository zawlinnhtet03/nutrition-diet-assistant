-- Nutrion Supabase pgvector + Full-Text Hybrid Search (Reciprocal Rank Fusion)
-- Run once in Supabase SQL Editor. Idempotent (safe to re-run).

-- Raise session maintenance_work_mem so index creation succeeds on Supabase Free Tier (default 32 MB)
set maintenance_work_mem = '128MB';

-- 1. Enable pgvector if not already enabled
create extension if not exists vector;

-- 2. Base embeddings table (1536-dim matches gemini-embedding-001 @ output_dimensionality=1536
--    and text-embedding-3-small)
create table if not exists public.embeddings (
    id uuid primary key default gen_random_uuid(),
    content text not null,
    metadata jsonb not null default '{}'::jsonb,
    embedding vector(1536) not null
);

-- 3. Generated tsvector column + GIN index for lexical BM25-like search
alter table public.embeddings
    add column if not exists fts tsvector
    generated always as (to_tsvector('english', coalesce(content, ''))) stored;

create index if not exists embeddings_fts_idx
    on public.embeddings using gin (fts);

create index if not exists embeddings_metadata_idx
    on public.embeddings using gin (metadata);

-- 4. Standard dense similarity RPC (fallback)
create or replace function public.match_documents(
    query_embedding vector(1536),
    match_count int default 8,
    filter jsonb default '{}'::jsonb
)
returns table (
    id uuid,
    content text,
    metadata jsonb,
    similarity float
)
language sql stable
as $$
    select
        e.id,
        e.content,
        e.metadata,
        1 - (e.embedding <=> query_embedding) as similarity
    from public.embeddings e
    where e.metadata @> filter
    order by e.embedding <=> query_embedding
    limit match_count;
$$;

-- 5. Hybrid RRF RPC combining pgvector dense rank + PostgreSQL full-text rank
create or replace function public.match_documents_hybrid(
    query_text text,
    query_embedding vector(1536),
    match_count int default 8,
    full_text_weight float default 1.0,
    semantic_weight float default 1.0,
    rrf_k int default 60,
    filter jsonb default '{}'::jsonb
)
returns table (
    id uuid,
    content text,
    metadata jsonb,
    similarity float,
    rrf_score float
)
language sql stable
as $$
    with full_text as (
        select
            e.id,
            row_number() over (
                order by ts_rank_cd(e.fts, websearch_to_tsquery('english', query_text)) desc
            ) as rank_ix
        from public.embeddings e
        where e.metadata @> filter
          and e.fts @@ websearch_to_tsquery('english', query_text)
        limit least(match_count, 30) * 2
    ),
    semantic as (
        select
            e.id,
            1 - (e.embedding <=> query_embedding) as similarity,
            row_number() over (order by e.embedding <=> query_embedding) as rank_ix
        from public.embeddings e
        where e.metadata @> filter
        order by e.embedding <=> query_embedding
        limit least(match_count, 30) * 2
    )
    select
        e.id,
        e.content,
        e.metadata,
        coalesce(s.similarity, 1 - (e.embedding <=> query_embedding)) as similarity,
        (
            coalesce(full_text_weight / (rrf_k + ft.rank_ix), 0.0) +
            coalesce(semantic_weight / (rrf_k + s.rank_ix), 0.0)
        ) as rrf_score
    from full_text ft
    full outer join semantic s on ft.id = s.id
    join public.embeddings e on e.id = coalesce(ft.id, s.id)
    order by rrf_score desc
    limit match_count;
$$;

-- 6. Read-only RLS policy so sb_publishable_... can query embeddings safely
alter table public.embeddings enable row level security;

drop policy if exists "Allow public read on embeddings" on public.embeddings;
create policy "Allow public read on embeddings"
    on public.embeddings
    for select
    using (true);
