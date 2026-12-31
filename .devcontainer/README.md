# Docker Services

### Latex:

The following shell commands create a docker image, and then create a container to compile the latex before cleaning up said container.

```sh
# run from repo root

# create docker image (re-run when adding new packages)
docker compose -f .devcontainer/docker-compose.yml build latex

# compile latex
PUID=$(id -u) PGID=$(id -g) docker compose -f .devcontainer/docker-compose.yml run --rm latex
```

### App:

n/a