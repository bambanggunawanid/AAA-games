import { describe, expect, it } from 'vitest';
import { cleanName, codeChars, crashLine, forInput, gap, hex, inviteWords, ordinal, pingText, placeWords, points, raceTime, roomCode, serverTitle, serverWords, speedIn, unitName } from '../../src/ui/format.ts';

describe('times', () => {
  it('prints minutes, seconds and hundredths', () => {
    expect(raceTime(0)).toBe('0:00.00');
    expect(raceTime(161380)).toBe('2:41.38');
    expect(raceTime(9070)).toBe('0:09.07');
    expect(raceTime(725004)).toBe('12:05.00');
  });
  it('cuts instead of rounding, so a time never reads better or worse than the clock that ran', () => {
    expect(raceTime(59999)).toBe('0:59.99');
    expect(raceTime(161389.9)).toBe('2:41.38');
    expect(raceTime(1990, 1)).toBe('0:01.9');
    expect(raceTime(59999, 0)).toBe('0:59');
  });
  it('is not thrown off by binary fractions', () => {
    for (let t = 0; t < 100000; t += 10) expect(raceTime(t / 1000 * 1000)).toBe(raceTime(t));
    expect(raceTime(0.29 * 1000)).toBe('0:00.29');
  });
  it('says nothing where there is no time, and never goes below zero', () => {
    expect(raceTime(null)).toBe('');
    expect(raceTime(NaN)).toBe('');
    expect(raceTime(-2400)).toBe('0:00.00');
  });
  it('shows gaps that add up with the printed times', () => {
    expect(gap(165513, 161380)).toBe('+4.13');
    expect(gap(224410, 161380)).toBe('+1:03.03');
    expect(gap(161389, 161380)).toBe('');           // both read 2:41.38
    expect(gap(161390, 161389)).toBe('+0.01');      // 2:41.39 and 2:41.38
    expect(gap(null, 161380)).toBe('');
    expect(gap(161380, null)).toBe('');
  });
});

describe('speed and numbers', () => {
  it('converts metres per second', () => {
    expect(speedIn(21.9, 'mph')).toBe(49);
    expect(speedIn(21.9, 'kmh')).toBe(79);
    expect(speedIn(-1, 'mph')).toBe(0);
    expect(speedIn(NaN, 'kmh')).toBe(0);
    expect([unitName('mph'), unitName('kmh')]).toEqual(['mph', 'km/h']);
  });
  it('groups thousands', () => {
    expect([0, 999, 1000, 12480, 1234567].map(points)).toEqual(['0', '999', '1,000', '12,480', '1,234,567']);
  });
  it('writes places as words', () => {
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 111].map(ordinal)).toEqual(['1st', '2nd', '3rd', '4th', '11th', '12th', '13th', '21st', '22nd', '23rd', '111th']);
    expect([placeWords(1), placeWords(12), placeWords(13)]).toEqual(['First place', 'Twelfth place', '13th place']);
  });
  it('leaves an unknown ping out', () => { expect([pingText(-1), pingText(0), pingText(48.4)]).toEqual(['', '0 ms', '48 ms']); });
  it('writes colours', () => { expect([hex(0xffd23f), hex(0xa), hex(0x1ffffff)]).toEqual(['#ffd23f', '#00000a', '#ffffff']); });
});

describe('names and room codes', () => {
  it('keeps a name on one line and at 16 characters', () => {
    expect(cleanName('  Mira   the  quick ')).toBe('Mira the quick ');
    expect(cleanName('Wilhelmina Wolfe-Hart')).toBe('Wilhelmina Wolfe');
    expect(cleanName('a\u202eb\u200bc\n')).toBe('abc');
    expect([...cleanName('🛹'.repeat(20))]).toHaveLength(16);
  });
  it('only lets code characters through while typing', () => {
    expect(codeChars('Amber Gull_42!')).toBe('amber-gull-42');
    expect(codeChars('x'.repeat(40))).toHaveLength(16);
  });
  it('finds the code in whatever was pasted', () => {
    expect(roomCode(' AMBER-gull-42 ')).toBe('amber-gull-42');
    expect(roomCode('https://ride.example/?room=amber-gull-42&x=1')).toBe('amber-gull-42');
    expect(roomCode('https://ride.example/play#room=Tide-7')).toBe('tide-7');
    expect(roomCode('https://ride.example/r/sunny-cove-11/')).toBe('sunny-cove-11');
    expect(roomCode('https://ride.example/#sunny-cove-11')).toBe('sunny-cove-11');
    expect(roomCode('https://ride.example/')).toBe('');
    expect(roomCode('--')).toBe('');
    expect(roomCode('?room=%E0%A4%A')).toBe('e0a4a');       // a broken link still gives something to try
  });
});

describe('advice for the control in hand', () => {
  it('leaves keyboard lines alone', () => { expect(forInput('Hold space sooner', 'keys')).toBe('Hold space sooner'); });
  it('names the control that is there', () => {
    expect(forInput('Hold space sooner', 'touch')).toBe('Hold slide sooner');
    expect(forInput('Hold space sooner', 'pad')).toBe('Hold A sooner');
    expect(forInput('Space to ride on', 'touch')).toBe('Tap to ride on');
    expect(forInput('Space to ride on', 'pad')).toBe('A to ride on');
    expect(forInput('Leave more space', 'mouse')).toBe('Leave more space');
  });
  it('adds how to go on after a crash, once', () => {
    expect(crashLine('Hold space sooner', 'keys')).toBe('Hold space sooner. Space to ride on');
    expect(crashLine('Hold space sooner.', 'touch')).toBe('Hold slide sooner. Tap to ride on');
    expect(crashLine('Stay off the gravel. Space to ride on', 'pad')).toBe('Stay off the gravel. A to ride on');
    expect(crashLine('', 'keys')).toBe('Space to ride on');
  });
});

describe('friends', () => {
  it('are told what it takes to get into a room on this phone', () => {
    expect(inviteWords({ code: 'amber-gull-42', link: 'https://ride.example.com/?room=amber-gull-42' })).toBe('Ride with me in Duskline: https://ride.example.com/?room=amber-gull-42');
    expect(inviteWords({ code: 'amber-gull-42', link: 'http://192.168.1.23:8787/?room=amber-gull-42', phone: { address: 'http://192.168.1.23:8787' } })).toBe('Ride with me in Duskline, room amber-gull-42. Join the Wi-Fi I am on, then open http://192.168.1.23:8787/?room=amber-gull-42');
  });
  it('read whose rooms these are, and a long address ends its line behind a slash', () => {
    expect(serverTitle('ride.example.com')).toBe('On ride.example.com'); expect(serverTitle('games.example.com:8443/a/duskline').split('\u200b')).toEqual(['On games.example.com:8443/', 'a/', 'duskline']);
  });
  it('hear what may be wrong when a server does not answer, and at home that is the Wi-Fi', () => {
    expect([serverWords(null, 'ride.example.com'), serverWords(true, 'ride.example.com'), serverWords(false, 'ride.example.com')]).toEqual(['Looking for rooms.', 'No open room right now.', 'It does not answer.']);
    for (const at of ['192.168.1.23:8787', '10.0.0.7']) expect(serverWords(false, at)).toContain('hotspot'); expect(serverWords(false, '1st.example.com')).toBe('It does not answer.');
  });
});
