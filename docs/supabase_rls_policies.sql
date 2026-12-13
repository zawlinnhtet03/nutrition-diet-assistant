-- Nutrion Supabase Row Level Security (RLS) Policies for App Tables
-- Enables pure SUPABASE_URL + SUPABASE_PUBLISHABLE_KEY operation without DATABASE_URL.
-- Run once in Supabase SQL Editor. Idempotent (safe to re-run).

-- 1. users (owner-only read/write)
alter table public.users enable row level security;
drop policy if exists "Users can manage own profile" on public.users;
create policy "Users can manage own profile"
    on public.users
    for all
    using (auth.uid() = id)
    with check (auth.uid() = id);

-- 2. chat_sessions (owner-only read/write)
alter table public.chat_sessions enable row level security;
drop policy if exists "Users can manage own chat sessions" on public.chat_sessions;
create policy "Users can manage own chat sessions"
    on public.chat_sessions
    for all
    using (auth.uid() = user_id)
    with check (auth.uid() = user_id);

-- 3. chat_history (owner-only read/write)
alter table public.chat_history enable row level security;
drop policy if exists "Users can manage own chat history" on public.chat_history;
create policy "Users can manage own chat history"
    on public.chat_history
    for all
    using (auth.uid() = user_id)
    with check (auth.uid() = user_id);

-- 4. meal_logs (owner-only read/write)
alter table public.meal_logs enable row level security;
drop policy if exists "Users can manage own meal logs" on public.meal_logs;
create policy "Users can manage own meal logs"
    on public.meal_logs
    for all
    using (auth.uid() = user_id)
    with check (auth.uid() = user_id);

-- 5. nutrition_analysis (owner-only via parent meal_logs.user_id)
alter table public.nutrition_analysis enable row level security;
drop policy if exists "Users can manage own nutrition analysis" on public.nutrition_analysis;
create policy "Users can manage own nutrition analysis"
    on public.nutrition_analysis
    for all
    using (
        exists (
            select 1 from public.meal_logs m
            where m.id = nutrition_analysis.meal_log_id
              and m.user_id = auth.uid()
        )
    )
    with check (
        exists (
            select 1 from public.meal_logs m
            where m.id = nutrition_analysis.meal_log_id
              and m.user_id = auth.uid()
        )
    );

-- 6. user_preferences (owner-only read/write)
alter table public.user_preferences enable row level security;
drop policy if exists "Users can manage own preferences" on public.user_preferences;
create policy "Users can manage own preferences"
    on public.user_preferences
    for all
    using (auth.uid() = user_id)
    with check (auth.uid() = user_id);
