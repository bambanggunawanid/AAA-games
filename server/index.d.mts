/** Types for the tests; the server itself is plain JavaScript. */
export interface ServerOptions {
  port?: number;                         // 0 picks a free one
  host?: string;
  dist?: string;                         // folder with the built game
  trustProxy?: number;                   // proxies in front whose X-Forwarded-For counts
  limits?: Partial<typeof import('./rooms.mjs').LIMITS>;
  data?: string;                         // folder for the fastest times, empty keeps them in memory only
  warm?: boolean;                        // compress everything at the start
}
export interface RunningServer {
  port: number;
  stats(): { rooms: number; players: number };
  close(): Promise<void>;
}
export function startServer(o?: ServerOptions): Promise<RunningServer>;
