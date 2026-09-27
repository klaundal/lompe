# Steady-state reference provenance

`steady_state_main_1201ffe.json` was generated from protected Lompe main at
commit `1201ffee8c62ab88425b914ba224c8f48817b92c`. The case itself and the
legacy/refactored API mapping are in `tests/steady_state_case.py`.

The reference can be regenerated without switching the active worktree:

```bash
repo_root=/path/to/lompe
archive_dir=$(mktemp -d)

git -C "$repo_root" archive \
    --format=tar \
    --output="$archive_dir/main.tar" \
    1201ffee8c62ab88425b914ba224c8f48817b92c
tar -xf "$archive_dir/main.tar" -C "$archive_dir"

PYTHONPATH="$archive_dir" \
PYTHONDONTWRITEBYTECODE=1 \
MPLCONFIGDIR=/tmp/lompe-mpl \
python "$repo_root/tests/steady_state_case.py" \
    > "$repo_root/tests/reference/steady_state_main_1201ffe.json"
```

The extracted archive is disposable. The active branch and dirty worktree are
not modified by this procedure.
