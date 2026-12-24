# Build from the folder above:  docker build -f server/Dockerfile -t duskline .
FROM node:22-alpine AS tools
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci

# Models, pictures and sound are 140 MB and seldom change. On their own they are built and stored once, not with every update.
FROM tools AS assets
COPY tools/*.mjs tools/
COPY public dist
RUN --mount=type=cache,target=/app/.cache npm run build:assets

FROM tools AS program
COPY index.html tsconfig.json vite.config.ts ./
COPY src src
RUN npm run build:program

FROM node:22-alpine
LABEL duskline=game
WORKDIR /app
ENV NODE_ENV=production PORT=8787
COPY package.json package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force
RUN mkdir -p server/data && chown node server/data
COPY --from=assets /app/dist dist
COPY --from=program /app/dist dist
COPY server/*.mjs server/
VOLUME /app/server/data
USER node
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s CMD wget -qO /dev/null "http://127.0.0.1:$PORT/health" || exit 1
CMD ["node", "server/index.mjs"]
