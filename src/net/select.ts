/** Which way of playing together works on this page. */
import type { NetEnv } from './env.ts';
import { NO_ROOMS, createArtifactTransport, isHosted, roomCapability } from './transport-artifact.ts';
import { createTabTransport } from './transport-local.ts';
import { createServerTransport, probeServer } from './transport-server.ts';
import type { Transport } from './types.ts';

export interface OnlineAvailability {
  kind: Transport['kind'];                               // the transport that rooms would use
  canPlayOnline: boolean;                                // rooms work here, at least between tabs
  reach: 'friends' | 'tabs' | 'nobody';                  // who can join
  onlineNote: string;                                    // one plain sentence for the interface
}
export interface FindOptions { server?: string; env?: NetEnv; WebSocket?: typeof WebSocket }

type Found = { transport: Transport; says: OnlineAvailability };

const known = new Map<string, { until: number; found: Promise<Found> }>();

async function look(o: FindOptions): Promise<Found> {
  if (!o.server && await roomCapability()) return {
    transport: createArtifactTransport(o),
    says: { kind: 'artifact', canPlayOnline: true, reach: 'friends', onlineNote: 'Everyone who can open this page can join with the room code.' },
  };
  const server = { url: o.server, env: o.env, WebSocket: o.WebSocket };
  if (await probeServer(server)) return {
    transport: createServerTransport(server),
    says: { kind: 'server', canPlayOnline: true, reach: 'friends', onlineNote: 'Friends anywhere can join with your link.' },
  };
  const transport = createTabTransport(o);
  if (isHosted()) return { transport, says: { kind: 'local', canPlayOnline: false, reach: 'nobody', onlineNote: NO_ROOMS } };
  const tabs = typeof BroadcastChannel === 'function';
  return {
    transport,
    says: {
      kind: 'local', canPlayOnline: tabs, reach: tabs ? 'tabs' : 'nobody',
      onlineNote: tabs ? 'No game server answered, so a room only connects tabs of this browser.' : 'No game server answered, so there is nobody to ride with.',
    },
  };
}

/** The best transport here. Good news is kept, bad news only for a few seconds, so a server started later is found. */
export function findTransport(o: FindOptions = {}): Promise<Found> {
  const key = o.server ?? '', now = Date.now(), old = known.get(key);
  if (old && now < old.until) return old.found;
  const entry = { until: now + 5000, found: look(o) };
  known.set(key, entry);
  void entry.found.then(({ says }) => { if (says.reach === 'friends') entry.until = now + 60000; });
  return entry.found;
}

/** What the interface can say about playing together. Never throws, takes at most a few seconds, cheap to repeat. */
export const onlineAvailability = async (o: FindOptions = {}): Promise<OnlineAvailability> => (await findTransport(o)).says;
