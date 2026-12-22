import type { IncomingMessage } from 'node:http';
export interface Times {
  readonly loaded: Promise<void>;
  count(): number;
  serve(req: IncomingMessage, url: URL, who: string, reply: (status: number, body: object) => unknown): Promise<unknown>;
  close(): Promise<void>;
}
export function createTimes(o?: { file?: string; now?: () => number }): Times;
