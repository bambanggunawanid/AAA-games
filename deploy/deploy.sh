#!/bin/sh
# Puts this version of Duskline on the machine it runs on: built and tried first, and only then in place of the running one.
# .github/workflows/deploy.yml calls it. By hand:  sudo deploy/deploy.sh   or with a port:  sudo DUSKLINE_PORT=8788 deploy/deploy.sh
set -eu
cd "$(dirname "$0")"

# Does this container hand out the page? It gets some time to start, unless it has ended already.
answers() {
  for _ in $(seq 20); do
    if docker exec "$1" wget -T 3 -qO /dev/null http://127.0.0.1:8787/ 2> /dev/null; then return 0; fi
    if [ "$(docker inspect --format '{{.State.Running}}' "$1")" != true ]; then return 1; fi
    sleep 1
  done
  return 1
}

docker compose build

echo "Trying the new version ..."
trial=$(docker compose run --detach --env DATA= game)   # the same limits as the real one, but no port and no list of times
trap 'docker rm --force "$trial" > /dev/null' EXIT
trap 'exit 1' HUP INT TERM
if ! answers "$trial"; then
  docker logs "$trial" >&2
  echo "The new version does not work. The one that is running stays." >&2
  exit 1
fi

if docker compose up --detach --wait --wait-timeout 120 && answers "$(docker compose ps --quiet game)"; then
  docker tag duskline duskline:good
  docker image prune --force --filter label=duskline > /dev/null   # the versions before this one, nothing else
  echo "Duskline is up on http://127.0.0.1:${DUSKLINE_PORT:-8787}"
  exit 0
fi

docker compose logs --tail 30 game >&2
if docker image inspect duskline:good > /dev/null 2>&1; then
  echo "The new version does not run here. Going back to the one before." >&2
  docker tag duskline:good duskline
  docker compose up --detach --force-recreate --wait --wait-timeout 120
fi
exit 1
