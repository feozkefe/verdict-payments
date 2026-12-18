# syntax=docker/dockerfile:1

# Full (non-slim) image: it has g++/libstdc++ headers, needed to link the
# static ONNX Runtime. Only the build stage pays for the size.
FROM rust:1.97.0-trixie AS build
WORKDIR /app
# The image pins the toolchain; rust-toolchain.toml is for local and CI use.
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
# The demo page is compiled into the binary (include_str!).
COPY web ./web
# ort downloads a static ONNX Runtime build at compile time (cdn.pyke.io);
# the binary needs no separate libonnxruntime.so.
RUN cargo build --release --locked -p verdict-api

FROM debian:trixie-slim AS runtime
COPY --from=build /app/target/release/verdict-api /usr/local/bin/verdict-api
# Model, its metadata/typical values and the policy; read at start-up.
WORKDIR /app
COPY models ./models
# Numeric UID: no user database entry needed, still not root.
USER 10001:10001
ENV PORT=8080
EXPOSE 8080
CMD ["verdict-api"]
