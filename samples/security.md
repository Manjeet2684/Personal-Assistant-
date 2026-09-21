# AEGIS Security Model

## Authentication

Clients authenticate with a signed JWT in the `Authorization: Bearer` header.
The gateway validates the signature with the HS256 shared secret, checks the
`exp` claim, and rejects any token issued by an unknown issuer. A failed
validation returns `HTTP 401` with the error code `INVALID_TOKEN`.

## Roles

The `roles` claim carries a list of role names. Three roles exist:

- `VIEWER` may read account and payment records.
- `OPERATOR` may read everything a viewer can and may retry failed payments.
- `ADMIN` is the only role permitted to create payments through
  `POST /api/payments`, and it is also the only role allowed to change rate
  limit configuration at runtime.

A request carrying a valid token but an insufficient role returns `HTTP 403`
with the error code `FORBIDDEN`.

## Rate Limiting

Limits are applied per subject claim, not per IP address. Exceeding the limit
returns `HTTP 429` with the error code `RATE_LIMITED` and a `Retry-After`
header.

## Secret Handling

The JWT secret and the Redis password are supplied as environment variables.
They are never written to logs; the logging filter redacts any value whose key
matches `secret`, `password` or `token`.
