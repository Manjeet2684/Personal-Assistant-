# AEGIS Gateway

AEGIS is an API gateway that fronts the internal payment and account services.

## Running locally

The gateway exposes port 8080 for HTTP traffic and port 8081 for the management
endpoints. Redis must be reachable on port 6379 before the gateway starts
accepting traffic.

```bash
docker compose up -d redis
./mvnw spring-boot:run
```

## Modules

| Module | Purpose |
| --- | --- |
| `aegis-gateway` | Routing, authentication, rate limiting |
| `aegis-common` | Shared error model and DTOs |

## Health

`GET /actuator/health` reports the status of the gateway, Redis and the
downstream circuit breakers.
