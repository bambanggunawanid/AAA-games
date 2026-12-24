# Duskline on your own machine

Your machine builds the game from GitHub, tries it, and only then puts it in place of the running one. A **GitHub runner** on the
machine waits for new versions, and a **Cloudflare Tunnel** gives it an https address. Both only call out, so no port has to be open,
and the machine may stand behind any router.

It needs 64-bit Linux, on Intel, AMD or ARM, with 2 GB of memory and 5 GB of free disk. Below, `ride.example.com` stands for your own address.

## 1. Make the repository private

Do this **before** the runner. A runner does what a workflow in the repository tells it, and in a public repository a stranger can send
one with a pull request. GitHub advises using your own runners with private repositories only.

> **Settings → General → Danger Zone → Change repository visibility**

If it has to stay public: **Settings → Actions → General → Approval for running fork pull request workflows from contributors**, choose
**Require approval for all external contributors**, and never approve a run that you have not read.

## 2. Docker and the runner

On the machine, once:

```sh
curl -fsSL https://get.docker.com | sudo sh
sudo useradd --create-home --shell /bin/bash --groups docker runner
sudo -iu runner
```

You are now the user `runner`. On GitHub open **Settings → Actions → Runners → New self-hosted runner**, choose Linux and your processor, and
run the commands from that page, all but the last one (`./run.sh`). Enter answers every question. Then make it a service, so that it
also starts with the machine:

```sh
exit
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

If cloudflared runs in Docker, `127.0.0.1` is its own container. Then let it into the network of the game after step 4, with
`docker network connect duskline_default <name of its container>`, and use `http://game:8787`.

## 4. Start

> **Actions → Deploy → Run workflow**

The first time takes a few minutes, later ones seconds. When it is green, open your address. If every push should do the same from now on,
add the variable `AUTO_DEPLOY` with the value `true` under **Settings → Secrets and variables → Actions → Variables**.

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
| Is it up? | `curl http://127.0.0.1:8787/health` on the machine |
| What does it say? | `docker logs duskline-game-1` |
| Is it all there? | `node tools/together.mjs --at https://ride.example.com/` on a computer with this repository: two browsers ride together |
| The run waits for a runner | it is not there: `sudo systemctl status 'actions.runner.*'` |
| `config.sh` misses Libicu | `sudo /home/runner/actions-runner/bin/installdependencies.sh`, then again |
| A red run | the version that was running still runs. The log of the run says what is wrong |
| Port 8787 is taken | add a variable `DUSKLINE_PORT` with another number, and put that number into the Service URL |
| Back to an older version | **Run workflow** lets you choose a branch or tag |
| Without GitHub | `git clone` the repository on the machine and call `deploy/deploy.sh`; for an update `git pull` and the same again |
| Remove it | `docker compose -p duskline down`, and with `--volumes` the fastest times go as well |
