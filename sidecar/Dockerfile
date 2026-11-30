FROM golang:1.27.4-alpine@sha256:70bd7ddea8b6cbe5d6943cde279d6b67feb10cc924fb9100d1d8757c1575b280 AS build
WORKDIR /src
COPY go.mod go.sum *.go ./
COPY policy/ policy/
ENV GOTOOLCHAIN=local
RUN CGO_ENABLED=0 go build -mod=readonly -trimpath -buildvcs=false \
    -ldflags="-s -w -buildid=" -o /inference-sidecar .

FROM scratch
COPY --from=build /inference-sidecar /inference-sidecar
ENTRYPOINT ["/inference-sidecar"]
