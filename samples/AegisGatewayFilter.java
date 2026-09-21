package com.aegis.gateway.filter;

import com.aegis.common.error.ErrorCode;
import io.jsonwebtoken.Claims;
import io.jsonwebtoken.Jwts;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

/**
 * Entry filter for every request that reaches the gateway. Performs JWT
 * validation first, then applies the Redis-backed rate limiter.
 */
@Component
public class AegisGatewayFilter {

    private static final Logger log = LoggerFactory.getLogger(AegisGatewayFilter.class);
    private static final String BEARER_PREFIX = "Bearer ";

    private final RedisRateLimiter rateLimiter;
    private final String jwtSecret;

    public AegisGatewayFilter(RedisRateLimiter rateLimiter, String jwtSecret) {
        this.rateLimiter = rateLimiter;
        this.jwtSecret = jwtSecret;
    }

    public Mono<Void> filter(ServerWebExchange exchange) {
        Claims claims = validateJwt(exchange);
        if (claims == null) {
            return reject(exchange, HttpStatus.UNAUTHORIZED, ErrorCode.INVALID_TOKEN);
        }
        if (!rateLimiter.tryAcquire(claims.getSubject())) {
            return reject(exchange, HttpStatus.TOO_MANY_REQUESTS, ErrorCode.RATE_LIMITED);
        }
        return exchange.getResponse().setComplete();
    }

    /**
     * Validates the bearer token signature and expiry. Returns null when the
     * token is missing, malformed, expired or signed with an unknown key.
     */
    public Claims validateJwt(ServerWebExchange exchange) {
        String header = exchange.getRequest().getHeaders().getFirst("Authorization");
        if (header == null || !header.startsWith(BEARER_PREFIX)) {
            log.debug("request rejected: missing bearer token");
            return null;
        }
        String token = header.substring(BEARER_PREFIX.length());
        try {
            return Jwts.parserBuilder()
                    .setSigningKey(jwtSecret.getBytes())
                    .build()
                    .parseClaimsJws(token)
                    .getBody();
        } catch (Exception ex) {
            log.debug("jwt validation failed: {}", ex.getClass().getSimpleName());
            return null;
        }
    }

    private Mono<Void> reject(ServerWebExchange exchange, HttpStatus status, ErrorCode code) {
        exchange.getResponse().setStatusCode(status);
        exchange.getResponse().getHeaders().add("X-Error-Code", code.name());
        return exchange.getResponse().setComplete();
    }
}
