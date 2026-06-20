# Migrations

`db/schema.sql` is the canonical, idempotent schema — applied automatically on first
container init and re-runnable via `make db-migrate`. Add incremental, numbered SQL files
here (e.g. `002_add_xyz.sql`) for changes that can't be expressed idempotently in `schema.sql`.
