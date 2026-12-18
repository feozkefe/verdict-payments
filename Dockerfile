# syntax=docker/dockerfile:1

FROM rust:1.97.0-slim-trixie AS build
WORKDIR /app
# The image pins the toolchain; rust-toolchain.toml is for local and CI use.
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
# Workspace member; only its sources are needed to resolve the workspace.
COPY bench/runtime-probe ./bench/runtime-probe
RUN cargo build --release --locked -p verdict-api

FROM debian:trixie-slim AS runtime
COPY --from=build /app/target/release/verdict-api /usr/local/bin/verdict-api
# Numeric UID: no user database entry needed, still not root.
USER 10001:10001
ENV PORT=8080
EXPOSE 8080
CMD ["verdict-api"]
