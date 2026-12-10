create table if not exists public.analyses (
    id text primary key,
    original_filename text not null,
    stored_filename text not null,
    annotated_filename text,
    created_at timestamptz not null,
    total_detections integer not null default 0,
    latitude double precision,
    longitude double precision,
    location_name text,
    detections jsonb not null default '[]'::jsonb
);

create index if not exists analyses_created_at_idx
    on public.analyses (created_at desc);

alter table public.analyses enable row level security;
