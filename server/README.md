# The Duskline server

One small Node program that hands out the built game and connects the riders. It keeps the newest state of everybody in
a room in memory and passes changes on 30 times a second. There is no database; only the list of fastest times is kept, in one small file.

```sh
npm ci
npm run play          # builds the game, then serves it on http://localhost:8787
```

`npm start` serves an existing build. For a room, one person creates it and sends the code or the link to the others.

**WebGPU needs https.** Browsers only offer it to pages from `https://` or from `localhost`; elsewhere the
game draws its light picture with WebGL 2. The program itself speaks plain http, so for everybody except yourself something in front
of it has to add the certificate. Each recipe does that.
Visitors who come through Cloudflare without https are sent on to it.

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8787` | port to listen on |
| `HOST` | every address | set `127.0.0.1` when a proxy on the same machine is the only visitor |
| `DATA` | `server/data` | folder where the fastest times are kept, one small file. Where it cannot be written they last until the next start |
| `TRUST_PROXY` | `0` | how many proxies stand in front. Then `X-Forwarded-For` tells visitors apart, and limits count per visitor |

`GET /health` answers `{"ok":true,"seconds":…,"rooms":…,"players":…}`. Rooms are on `/ws`, which a proxy must pass on as
a WebSocket. `GET /rooms` lists the rooms whose host lets everybody in, at most 50, fullest first and never older than a second:
`{"rooms":[{"v":2,"code":"amber-gull-42","host":"Mira","riders":5,"mode":0,"time":1,"phase":"lobby"}]}`. Any page may read it. Rooms
that are not open never show up there. A room disappears as soon as nobody hosts it any more. Limits, such as 16 riders in a room, stand at the top of `rooms.mjs`.

It needs little: ten races of twelve riders at once took a sixth of one processor core, 80 MB of memory and 45 Mbit/s.

The fastest times are what each browser says about itself, so this is a list among friends. If somebody spoils it, stop the server, delete
the rows from `times.json` in `DATA`, and start it again.

Run **one** instance. Rooms live in its memory, so two instances behind a load balancer would split friends up. A restart is
harmless: everybody is back in the room with the same rider a few seconds later, and a race goes on.

## Your own machine behind a Cloudflare Tunnel

No open port and no public address needed, and GitHub can bring every update: [`deploy/README.md`](../deploy/README.md).

## Your own server with a domain (Caddy)

Point the domain at the machine, install Node 22.12 or newer and [Caddy](https://caddyserver.com), then:

```sh
sudo git clone <this repository> /opt/duskline && cd /opt/duskline
sudo npm ci && sudo npm run build
```

`/etc/systemd/system/duskline.service`

```ini
[Unit]
Description=Duskline
After=network.target

[Service]
WorkingDirectory=/opt/duskline
ExecStart=/usr/bin/env node server/index.mjs
Environment=PORT=8787 HOST=127.0.0.1 TRUST_PROXY=1 DATA=/var/lib/duskline
StateDirectory=duskline
DynamicUser=yes
Restart=always

[Install]
WantedBy=multi-user.target
```

`/etc/caddy/Caddyfile`

```
ride.example.com {
	reverse_proxy 127.0.0.1:8787
}
```

```sh
sudo systemctl enable --now duskline && sudo systemctl reload caddy
```

Caddy fetches and renews the certificate by itself and passes WebSockets on without further settings.

## Any container host

```sh
docker build -f server/Dockerfile -t duskline .
docker run -p 8787:8787 -v duskline:/app/server/data -e TRUST_PROXY=1 duskline
```

Works wherever a container gets an https address and WebSockets pass through. Set the number of instances to exactly one, the
health check to `/health`, and turn off "scale to zero", which would cut off a room in the middle of a race. Many hosts choose
the port themselves through `PORT`, which is respected.

## LAN party

Needs Caddy on the machine that serves, for the certificate. In two terminals, with its address on the network, here 192.168.1.20:

```sh
HOST=127.0.0.1 TRUST_PROXY=1 npm start
```

```sh
sudo caddy reverse-proxy --from https://192.168.1.20 --to 127.0.0.1:8787 --internal-certs
```

Everybody opens `https://192.168.1.20` and accepts the warning about the home made certificate once. No internet is needed.
Caddy also makes its certificate known to the machine it runs on; `sudo caddy untrust` takes that back.

## A link for tonight

Again in two terminals:

```sh
HOST=127.0.0.1 TRUST_PROXY=1 npm start
```

```sh
cloudflared tunnel --url http://127.0.0.1:8787
```

`cloudflared` prints an https address that works for as long as it runs. Every other tunnel that carries WebSockets will do.

## While developing

`npm run dev` serves the sources on port 5173 and passes `/ws`, `/times` and `/rooms` on to port 8787, so keep `npm start` running next to it. Without
the server the game still opens rooms, but only between tabs of the same browser.
