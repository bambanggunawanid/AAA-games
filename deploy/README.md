# Duskline on your own machine

Your machine builds the game from GitHub, tries it, and only then puts it in place of the running one. A **GitHub runner** on the
machine waits for new versions, and a **Cloudflare Tunnel** gives it an https address. Both only call out, so no port has to be open,
and the machine may stand behind any router.

It needs 64-bit Linux with `sudo` and `curl`, on Intel, AMD or ARM, with 2 GB of memory and 5 GB of free disk. Below, `ride.example.com`
stands for your own address.

## 1. Make the repository private

Do this **before** the runner, and leave it so for as long as the runner exists. A runner does what a workflow in the repository tells
it, and in a public repository a stranger can send one with a pull request. GitHub advises using your own runners with private
repositories only.

> **Settings → General → Danger Zone → Change repository visibility**

If it has to stay public: **Settings → Actions → General → Approval for running fork pull request workflows from contributors**, choose
**Require approval for all external contributors**, and never approve a run that you have not read.

## 2. Docker and the runner

On the machine, once. Leave out the first line if Docker is already there, that is if `sudo docker compose version` and
`sudo docker buildx version` both answer.

```sh
curl -fsSL https://get.docker.com | sudo sh
sudo useradd --create-home --shell /bin/bash --groups docker runner
sudo -iu runner
```

You are now the user `runner`. On GitHub open **Settings → Actions → Runners → New self-hosted runner**, choose Linux and your processor, and
run the commands from that page, all but the last one (`./run.sh`). Enter answers every question.

Type `exit` to be yourself again. Then make the runner a service, so that it also starts with the machine:

```sh
sudo sh -c 'cd /home/runner/actions-runner && ./svc.sh install runner && ./svc.sh start'
```

The page on GitHub now shows it as **Idle**. Keep in mind that whoever may use Docker can do anything on the machine, and the runner may
use it: whatever is pushed to this repository runs there.

## 3. The address

In the Cloudflare dashboard open **Networking → Tunnels**. If a tunnel already runs on this machine, take that one. Otherwise create one and
run the command it shows for Linux on the machine. Then, in the tunnel, **Routes → Add route → Published application**:

| | |
|---|---|
| Subdomain | `ride` |
| Domain | `example.com` |
| Service URL | `http://127.0.0.1:8787` |

Cloudflare makes the DNS record by itself. Its free certificate covers one level below the domain: `ride.example.com` works,
`ride.games.example.com` would not.

Two kinds of tunnel need something else:

* **It has a `config.yml` on the machine.** Then its routes are in there. Put `- hostname: ride.example.com` with
  `service: http://127.0.0.1:8787` above the last rule, restart cloudflared, and run `cloudflared tunnel route dns <tunnel> ride.example.com` once.
* **It runs in Docker**, and not with `network_mode: host`. Then `127.0.0.1` is its own container, and the Service URL is `http://game:8787`.
  After step 4, let it into the network of the game: `sudo docker network connect duskline_default <name of its container>`, and again
  whenever that container is made anew. If it has a compose file, write it there for good: `networks: [default, game]` at the service and
  `networks: { game: { name: duskline_default, external: true } }` at the end.

## 4. Start

> **Actions → Deploy → Run workflow**

The first time takes a few minutes. When it is green, open your address on two devices, open a room on one and join it on the other.
If every push should do the same from now on, add the variable `AUTO_DEPLOY` with the value `true` under
**Settings → Secrets and variables → Actions → Variables**.

An update takes the game away for about a second. Riders in a room come back into it by themselves, and the fastest times stay.

## 5. If your line is slow: let Cloudflare keep the models

A first visit loads about 100 MB, later ones next to nothing, because the browser keeps every file until it changes. Cloudflare keeps
pictures and sound as well, but models only if a rule says so: **Caching → Cache Rules → Create rule**

| | |
|---|---|
| Hostname | equals `ride.example.com` |
| and URI Path | starts with `/assets/` |
| Then | **Eligible for cache** |

Nobody gets an old file that way: a changed file has a new address. For friends this is fine. For a crowd, read what Cloudflare's
[terms](https://www.cloudflare.com/service-specific-terms-application-services/) say about large files on the smaller plans first.

## Good to know

| | |
|---|---|
| Is it up? | `curl http://127.0.0.1:8787/health` on the machine, `https://ride.example.com/health` from anywhere |
| What does it say? | `sudo docker logs duskline-game-1` |
| The run waits for a runner | it is not there: `sudo systemctl status 'actions.runner.*'` |
| `config.sh` misses Libicu | `exit`, then `sudo /home/runner/actions-runner/bin/installdependencies.sh`, then `sudo -iu runner`, `cd actions-runner` and the `./config.sh` line again |
| A red run | its log says what is wrong, and the version from before is running. Only a port that is taken leaves nothing running |
| Port 8787 is taken | add the variable `DUSKLINE_PORT` with another number, beside `AUTO_DEPLOY`, and put that number into the Service URL |
| Back to an older version | open the last good run under **Actions** and choose **Re-run all jobs**, possible for 30 days. For an older one make a branch from that commit and choose it in **Run workflow** |
| Without GitHub | `git clone` the repository on the machine and call `sudo deploy/deploy.sh`; for an update `git pull` and the same again. A port of your own is named each time: `sudo DUSKLINE_PORT=8788 deploy/deploy.sh` |
| Remove the game | `sudo docker compose -p duskline down`; with `--volumes` the fastest times go as well |
| Remove the runner | `sudo sh -c 'cd /home/runner/actions-runner && ./svc.sh stop && ./svc.sh uninstall'`, then remove it under **Settings → Actions → Runners**. Do this before the repository becomes public again |
