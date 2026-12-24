#!/bin/sh
# Puts this version of Duskline on the machine it runs on: built and tried first, and only then in place of the running one.
# .github/workflows/deploy.yml calls it after every push; by hand it is the same:  deploy/deploy.sh
set -eu
cd "$(dirname "$0")"

docker compose build

echo "Trying the new version ..."
trial=$(docker compose run --detach --env DATA= game)   # the same limits as the real one, but no port and no list of times
trap 'docker rm --force "$trial" > /dev/null' EXIT
trap 'exit 1' INT TERM
left=30
until docker exec "$trial" wget -qO /dev/null http://127.0.0.1:8787/ 2> /dev/null; do
  left=$((left - 1))
  if [ "$left" = 0 ] || [ "$(docker inspect --format '{{.State.Running}}' "$trial")" != true ]; then
    docker logs "$trial" >&2
    echo "The new version does not work. The one that is running stays." >&2
    exit 1
  fi
  sleep 1
done

docker compose up --detach --wait --wait-timeout 120
docker image prune --force --filter label=duskline > /dev/null     # earlier versions of this game, nothing else
echo "Duskline is up on $(docker compose port game 8787)"
