# Security policy

Please report security problems privately through the repository's **Security** tab ("Report a vulnerability"),
not in a public issue.

Things worth reporting:

- the MCP server or hooks executing something they shouldn't, or reading files outside what a tool call names;
- `carpool_lookup` reading files outside the path it was given;
- a way for task text or a model reply to make carpool run commands or write files.

carpool sends your task text to whichever model backend you choose. It stores no credentials of its own: API keys
are read from the environment variables each backend documents.

Supported versions: the latest commit on `main`.

## Claude Code sessions

Queued work can edit your project. Use a trusted local `--check` command whose output is safe to send
to Claude during repairs. Interactive mode can resend the last request and headers to the configured
provider during idle periods. Use `carpool code --no-resends` to prevent this or launch `claude` directly.
Keep transcripts, configuration backups and `last-code-run.json` private. Review even aggregate
[experiment exports](docs/guides/session-measurement.md#local-experiment) before sharing them.
