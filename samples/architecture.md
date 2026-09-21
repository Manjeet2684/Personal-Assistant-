# AEGIS Architecture

## Request Flow

Every inbound request passes through the gateway filter chain in this order:
authentication, rate limiting, routing, and finally the resilience decorators
around the downstream call.

## Circuit Breaker

Each downstream service has its own circuit breaker instance. The gateway opens
the circuit once the failure rate across the sliding window reaches the
configured threshold of 50 percent over the last 20 calls.

While the circuit is open the gateway stops calling the downstream service
entirely and returns `HTTP 503` with the error code `SERVICE_UNAVAILABLE`. After
the wait duration of 30 seconds the breaker moves to half-open and allows three
trial calls through. If those succeed the circuit closes again; if any of them
fail the breaker reopens immediately.

## Timeouts and Retries

Downstream calls time out after 2 seconds. A timed-out call is retried at most
twice with exponential backoff. If every attempt fails the caller receives
`HTTP 504` with the error code `GATEWAY_TIMEOUT`. Retries are never applied to
non-idempotent requests such as `POST /api/payments`.

## Redis Dependency

Rate limiting state lives in Redis. When Redis becomes unavailable the gateway
does not reject traffic. It fails open: the rate limiter logs a warning, marks
itself degraded in the health endpoint, and allows requests through without
counting them. This is a deliberate availability trade-off, because losing Redis
should not take down the whole gateway.

## Observability

Every request is tagged with a correlation id that is propagated downstream in
the `X-Correlation-Id` header and included in all log lines.
