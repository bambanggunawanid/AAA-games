/** Outfits for rivals and for people who have not chosen one yet, picked so that a pack can be told apart from behind. */
import { usualLook } from '../game/roster.ts';
import type { Appearance } from '../net/types.ts';

const look = (who: 0 | 1, shirt: number, pants: number, helmet: number, shoes: number, skin: number, hair: number, board: number, wheels: number): Appearance => ({ who, gear: 0, shirt, pants, helmet, shoes, skin, hair, board, wheels });

export const LOOKS: readonly Appearance[] = [
  look(0, 0xeee4d0, 0x4c6084, 0x2a2928, 0x8b5c37, 0xd5a580, 0x3f2d22, 0, 0xe4562a),
  look(1, 0xdc9c34, 0x2c3852, 0xe9e0cc, 0xe4dece, 0xa4714c, 0x262220, 2, 0x70b9a8),
  look(0, 0xb5532e, 0xcdc3ad, 0x50545a, 0x2d2b29, 0x845538, 0x262220, 1, 0xf0b52f),
  look(1, 0x5d7f92, 0x353433, 0xd9551f, 0xc4a578, 0xf0d2ba, 0xa65c2d, 3, 0xe8dec8),
  look(0, 0x4a5a42, 0xb39c70, 0xe4aa30, 0x8f3d2c, 0xe6bd9d, 0xcfb181, 2, 0xe4562a),
  look(1, 0x74302a, 0x8a9fb4, 0x2a2928, 0xe4dece, 0x633f2b, 0x262220, 0, 0xd98583),
  look(0, 0x34425c, 0x5f6342, 0x8fb3c4, 0xbf8b2e, 0xbf8a63, 0x613f29, 3, 0x6f9ec2),
  look(1, 0xd6bb90, 0x8d4d2e, 0x38523f, 0x313e5a, 0xd5a580, 0x4f8080, 1, 0x714870),
  look(0, 0x383634, 0x4c6084, 0x702a24, 0x8b8984, 0x472e21, 0x262220, 2, 0xf0b52f),
  look(1, 0x8f9d7c, 0x5a5f66, 0xe9e0cc, 0x8b5c37, 0xe6bd9d, 0x9c794a, 0, 0x2e2d2c),
];
/** Rival number i, never in a shirt that one of the players wears. The first outfit is left to the player, who often has it. */
export function rivalLook(i: number, worn: Iterable<number> = []): Appearance {
  const taken = new Set(worn), rest = LOOKS.slice(1), free = rest.filter(l => !taken.has(l.shirt)), list = free.length ? free : rest; return list[i % list.length];
}
export const NICKNAMES = ['Pelican', 'Breeze', 'Coyote', 'Juniper', 'Marlin', 'Poppy', 'Cedar', 'Drift', 'Clover', 'Banks', 'Dune', 'Heron', 'Rook', 'Sage', 'Tern', 'Wilder'];
/** What an alien wears: the outfit of its kind. */
export const alienLook = (who: number): Appearance => usualLook(who);
