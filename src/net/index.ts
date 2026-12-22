/** The online layer.  `createMultiplayer()` is all the game needs, see types.ts for the contract. */
import { createMultiplayer as createRoomLogic, type MultiplayerOptions } from './multiplayer.ts';
import { findTransport } from './select.ts';
import type { Multiplayer } from './types.ts';

export type { MultiplayerOptions } from './multiplayer.ts';
export { onlineAvailability, type OnlineAvailability } from './select.ts';
export { cleanRoomCode, makeRoomCode } from './codes.ts';
export { cleanName } from './protocol.ts';

export function createMultiplayer(opts: MultiplayerOptions = {}): Multiplayer {
  return createRoomLogic(opts, async () => (await findTransport(opts)).transport);
}
