# Security policy

## Report a vulnerability

Send the report to adam@bobowski.dev with "stario-aiwire security" in the
subject. Do not open a public issue for it.

You get an answer within 3 working days. A fix for a confirmed issue ships
within 14 days, or the answer says why it needs longer. The release notes
name you, unless you ask otherwise.

## Supported versions

The latest minor release gets security fixes. The minor release before it
gets them for 3 months after the new one ships.

## What the library does with secrets

- An API key goes in a request header only, to the provider's `base_url`.
- Stario's client drops `authorization`, `cookie` and
  `proxy-authorization` when a redirect leaves the origin. The library's own
  auth middleware (`stario_aiwire.auth`) checks `request.left_origin` too.
- The library logs nothing. Your middleware sees the headers: redact them
  there before you log.
- Cloud credentials (`stario_aiwire.auth`) are read from the standard places
  (environment, `~/.aws/credentials`, Google ADC files, metadata servers)
  and kept in memory only. Tokens refresh before they expire.
- A tool that raises sends `"<ExceptionName>: <message>"` to the model. Use
  `run(..., on_tool_error=...)` to send less.
