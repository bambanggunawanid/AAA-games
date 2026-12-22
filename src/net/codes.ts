/** Room codes that can be read out across a table: "amber-gull-42". */
const FIRST = ('amber azure balmy blue brave breezy bright calm clear coral cosy crisp dusty early easy fair fast fresh gentle glad '
  + 'golden grand happy hazy honey indigo jolly kind lazy light lively long lucky mellow merry misty neat nimble olive pale '
  + 'proud quick quiet rosy ruby rusty salty sandy sharp shiny silver sleek smooth snug spry steady sunny swift tall tidy '
  + 'vivid warm windy zesty').split(' ');
const SECOND = ('agave bluff breeze canyon cliff comet cove coyote crab crane creek curve deck dune eagle ember falcon fern finch fox '
  + 'grove gull harbor hawk heron island kelp kite lark lemon lupine maple meadow moon oak otter owl palm pebble pine '
  + 'plover poppy puffin quail raven reef ridge river robin sage sail seal shore star sunset surfer tern tide trail truck '
  + 'turtle valley wave willow').split(' ');

export const makeRoomCode = (random: () => number = Math.random): string => {
  const pick = (list: string[]) => list[Math.floor(random() * list.length)];
  return `${pick(FIRST)}-${pick(SECOND)}-${10 + Math.floor(random() * 90)}`;
};

/** Whatever a person typed or pasted, also a whole link with room= in it, as a code of 1 to 16 of a-z 0-9 -, or ''. */
export function cleanRoomCode(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  let s = raw.slice(0, 4000).trim();
  const link = /[?&#](?:room|join|r)=([^&#\s]+)/i.exec(s);
  if (link) { try { s = decodeURIComponent(link[1]); } catch { s = link[1]; } }
  else if (/^[a-z]+:\/\//i.test(s)) s = /#([^#]+)$/.exec(s)?.[1] ?? '';
  return s.normalize('NFKD').toLowerCase()
    .replace(/[\s_.,/+\p{Pd}]+/gu, '-').replace(/[^a-z0-9-]/g, '').replace(/-{2,}/g, '-')
    .replace(/^-/, '').slice(0, 16).replace(/-$/, '');
}
