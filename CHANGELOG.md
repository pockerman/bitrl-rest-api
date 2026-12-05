# Changelog

## 1.0.0 (2026-12-05)

The first versioned release. Every endpoint is under `/api/v1`.

### Features

* Every environment is described by an `EnvSpec`, and one router builds its endpoints
* The version of the server, `GET /api/v1/api-info/version`
* The Docker image is published to the GitHub Container Registry, `ghcr.io/pockerman/bitrl-rest-api`

### Bug Fixes

* A truncated step ends the episode
* Numpy values in the responses are converted to JSON
* The restaurant environment is served, at `/restaurant-env`

### Refactoring

* The vector Acrobot environment is removed
