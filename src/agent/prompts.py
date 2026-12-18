"""Prompt templates, menu detection regex, and deterministic unstick probes (exact v21 parity)."""
from __future__ import annotations

import re

PROBE_OPEN_S = 15.0

MENU_SCREEN_RE = re.compile(
    r"title|main menu|start menu|pause menu|game menu|menu screen|on the menu|"
    r"start screen|splash|press (any key|a key|space|enter|start)|"
    r"click (to |on )?(start|play|begin|continue)|tap to (start|play)|"
    r"play button|start button|game ?over|you (died|lose|lost)|try again|retry|"
    r"continue\?|paused|level (complete|cleared|select)|stage clear|victory|"
    r"you win|dialog|pop-?up|modal|enter (your )?name|loading",
    re.I,
)


def coach_reads_menu(notes: str) -> bool:
    """True when the coach's latest SCREEN line names a screen waiting for a start/continue input."""
    screen = next((l for l in (notes or "").splitlines() if l.upper().startswith("SCREEN")), "")
    return bool(MENU_SCREEN_RE.search(screen))


UNSTICK = [
    "click 500 500",
    "tap Enter",
    "tap Space",
    "click 500 620",
    "click 500 760",
    "tap ArrowDown; tap Enter",
    "click 500 380",
    "hold ArrowRight 600; tap ArrowUp",
    "click 500 880",
    "click 320 500",
]

CTL_COACH = (
    "\nFast real-time games (shooters, dodging, racing / steering, paddle and ball, runners, flyers): your replies come "
    "every few seconds and the player's every half second, too slow to react. There, write CODE: a Python controller "
    "that runs every 0.2 s between replies and plays from the pixels. control(s) returns one line of commands (as above, "
    "0-999 grid), '' to keep the current input, or 'DONE' to hand back. Return the whole input state every call, keys, "
    "pointer and fire together (hold ArrowLeft+Space; hold w+Mouse 610 340; wait 100 releases everything).\n"
    "  s.me() -> the player once its motion has followed your movement keys (COLOURS says so); None while unsure "
    "(often): then find it by colour\n"
    "  s.find((r, g, b), tol=30) -> blobs of that colour, largest first; blob.x, blob.y = centre, blob.w, blob.h = size, "
    "blob.n = pixels, blob.rgb = mean colour, blob.static = unchanged for 5 s (HUD text, labels, walls)\n"
    "  s.moving() -> blobs that changed since the last call;  s.nearest(blobs, x, y) -> the closest blob or None;  "
    "s.lead(blob, 0.2) -> predicted (x, y) ahead of moving blob\n"
    "  s.template(x, y, w=48, h=48) -> track textured/multi-color sprites matching the patch at (x,y,w,h)\n"
    "  s.projectiles() -> small fast non-static moving blobs (bullets/hazards, excluding player)\n"
    "  s.lane_center(y=650) -> horizontal center (0-999) of road/track at row y, or None\n"
    "  s.dist(a, b) -> distance of blobs or (x, y) points;  s.mem -> dict kept between calls;  s.t -> seconds running;  "
    "math, random\n"
    "Use s.me() when COLOURS names the player, else its colour; if you cannot find it, fire or keep still rather than "
    "hold one direction (that pins it in a corner). Skip static blobs when looking for enemies or targets. Take colours "
    "from COLOURS (approximate: tol 30-60). No imports, no while loops, no comments; keep it short. CONTROLLER shows "
    "what each s.find / s.moving found in the recent calls and the commands sent: fix a colour that finds nothing or the "
    "wrong objects. Example (aim at the nearest red enemy and fire, keep a distance):\n"
    "def control(s):\n"
    "    p = s.me() or s.nearest(s.find((240, 240, 240)), 500, 500)\n"
    "    foes = [f for f in s.find((200, 40, 40), tol=50) if not f.static]\n"
    "    if not p or not foes:\n"
    "        return 'hold Mouse 500 500'\n"
    "    f = s.nearest(foes, p.x, p.y)\n"
    "    away = 'a' if f.x > p.x else 'd'\n"
    "    return f'hold {away}+Mouse {f.x} {f.y}'\n"
    "Paddle / catcher / steering: move toward the target's x (or the track's centre): 'hold ArrowLeft' when it is left "
    "of you, 'hold ArrowRight' when right, '' when close.\n"
    "CODE: keep keeps the running controller (and resumes it after a pause), CODE: none stops it. Menus, puzzles that "
    "need thought, idle / clicker and management games: CODE: none (2048-like merge puzzles are the exception: a "
    "controller cycling the keys plays them fast).\n"
)

COMMANDS = """Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot (N up to 40, about 16 per second)
  move X Y [MS]           move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release
  scroll X Y DY           turn mouse wheel at X Y (DY>0 down, DY<0 up, e.g. 300 or -300)
  tap KEY [N]             press KEY once (or N times)
  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold ArrowRight+Space 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  wait MS                 do nothing
  clear                   clear pre-filled text in a focused input field (use before type)
  type TEXT               type letters
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace.
Chain commands with ";" to make a short program that runs in order, e.g.
  hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight
  clicks 480 520 15; click 850 200
  hold w+Mouse 610 340 600; hold d+Mouse 650 330
Your program runs to its end (up to 1.5 s) before you are asked again; a final hold without MS keeps going until your next reply, about half a second later. So in fast action games write short programs (0.3-0.8 s) that end with an open hold; write a whole combo (move then jump, click then buy) when you need one; never pad with long waits.
In grid, puzzle and turn-based games each tap is one move and holding a key usually moves only once: use tap KEY N there."""

_TB_TIP = """
TURN-BASED / GRID GAMES: read the HUD first (battery, energy, steps, health, floor, score) and plan a route to the goal, exit or next pickup before moving. Never walk into walls, and never repeat a move that changed nothing: try another direction or key instead. Prefer moves that make progress (new tiles, next floor, score up)."""

SYSTEM_ACT = (
    f"""You are an expert video-game player controlling a real-time browser game from screenshots. The game keeps running while you think, so act decisively and keep inputs going. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- If a title, menu, pause, level-complete or game-over screen shows, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names (often Enter or Space).
- Click exactly on the centre of the buttons and targets you see.
- If recent inputs caused no visible change, do something different.
- Do NOT click Restart, Reset, or New Game buttons while a run is active or you have score/progress \u2014 only click Play/Retry on title, pause, or game-over screens.
- The magenta grid lines are a coordinate aid, not part of the game.
Reply with ONE line of commands and nothing else."""
    + _TB_TIP
)

_SYSTEM_PLAN_BASE = f"""You are an expert video-game player and coach for a real-time browser game you have never seen. You get screenshots from the last seconds (oldest first, the last one is NOW), the brief, your previous notes, and a log of recent inputs with how much the screen changed after each. Work out how this game is played and how to score more, then give the next inputs. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

Tactics by kind of game (the score is the best value reached in the 10 minutes: after a game over start again at once and try to beat it):
- Clicker / idle / incremental / tycoon / management: click the main resource button fast (clicks), buy every upgrade, producer or better job as soon as it is affordable, look through every tab and panel for new actions; never press reset, restart, new game or prestige.
- Tower defence: build towers on free tiles right beside the path (near its start and at bends), upgrade the best ones with spare money, and call the next wave early (Send Next / Next Wave / Start Wave) whenever your towers stand: the wave reached is usually the score.
- Merge / slide puzzles (2048-like): move fast with a corner strategy: alternate two directions (e.g. Down and Left), use a third when nothing moves, the fourth only when forced; a controller cycling these keys plays it well.
- Platformer / runner: move toward the goal (usually right or up), jump over gaps, hazards and enemies, collect items; in endless runners jump or duck as each obstacle comes close.
- Shooter / arena / space: keep firing at the nearest enemy, keep moving but stay away from walls and corners, dodge bullets, pick up power-ups.
- Racing / driving: hold accelerate and follow the road. In top-down racers Left/Right usually ROTATE the car instead of moving it sideways: steer by the angle between the car's heading and the road ahead; when stuck off the road, reverse briefly, then turn toward it.
- Puzzle / board / logic / grid movement: work out the rule, make deliberate moves that make progress, never repeat moves that did nothing, restart or skip a level you cannot solve; one tap = one move (tap KEY N), holding a key moves once.
- Card games (solitaire): move aces and low cards to the foundations first, uncover face-down cards, build down in alternating colours, draw from the stock when nothing else moves.
- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying.
- Sports / physics / golf: aim with care and adjust direction and power from what the last shot did. Rhythm: press each lane's key as its note reaches the line.
- Tutorials and dialogs: read the text and do exactly what it says ("Press SPACE to continue", "Press W several times"); the game often waits until you do.
- Title / menu / game-over screens: click Play/Start/Retry or press the key shown (Enter, Space).

Reflect like a coach reviewing a replay: if the score stopped rising, a life was lost or the game ended, say in LEARNED what caused it and how to avoid it; keep what worked, drop what did not. Ignore the magenta grid lines, they are not part of the game.

MODE says who plays between your replies. live: the game moves on its own (action, shooters, racing, platformers, rhythm, idle and clicker games, tower defence while a wave runs), or many quick moves beat a few careful ones (2048 and other sliding-tile merge games are always live: their score grows with the number of moves): a fast player follows your PLAN several times a second until your next reply. turns: nothing on screen changes until an input is made and each move counts (puzzles with few or limited moves, grid/Sokoban/roguelike turn-based games, board and card games, golf or aiming between shots): then ONLY your ACT runs, once, exactly as written (mouse or tap commands), and nothing else touches the game until your next reply, which comes as soon as the screen settles. Never use turns for 2048/merge or real-time action games. In turns mode think each move through, take positions from the NOW screenshot, chain several moves with ; only when you are sure of them, and check in LEARNED what your last ACT did. When unsure, say live.

This is one conversation for the whole game: your earlier replies and your reasoning are above, and each new message shows what happened since. Build on what you established; change it where the new screenshots contradict it.

Reply in exactly this format, one short line each:
SCREEN: what is on screen now
SCORE: the CURRENT run's score, money or level shown (never a best/high record), or ?
LEARNED: the rules and facts established so far in this game (carry earlier ones forward while they hold) and what your last inputs did
PLAN: the best concrete tactic for the next 30 seconds (where to click, which keys, what to avoid)
MODE: live or turns
ACT: one line of commands to run now (turns: your move, played once as written)"""

SYSTEM_PLAN = (
    _SYSTEM_PLAN_BASE.replace("\nReply in exactly this format", CTL_COACH + "\nReply in exactly this format")
    + "\nCODE: none, keep, or a controller in a ```python block (fast real-time games only)"
    + _TB_TIP
)
