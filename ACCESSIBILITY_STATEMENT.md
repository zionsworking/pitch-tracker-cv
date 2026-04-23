# Accessibility statement

## Why this exists

MLB The Show's Zone hitting interface requires the player to position a small
on-screen circle (the PCI) inside an even smaller strike zone with the left
analog stick, and to time a swing button press to within a few frames of the
ball crossing the plate. Pinpoint pitching requires drawing precise stick
gestures, sometimes in under a second.

For players with motor disabilities affecting fine motor control or reaction
time, these inputs are not achievable, even on the easiest difficulty.
Difficulty settings reduce CPU skill; they do not reduce the precision
required from the human player.

This project is an assistive input layer that performs the precision input on
the player's behalf, in modes where there is no human opponent and where the
only effect of the assistance is to let the player participate at all.

## Scope

Supported (offline, no human opponent):

- Diamond Dynasty vs CPU
- Conquest
- Moments
- Showdown (offline)
- Road to the Show
- March to October
- Franchise
- Custom League (offline)
- Practice / batting practice

Not supported, and actively blocked by the safety code:

- Diamond Dynasty Ranked / Events / Co-op
- Online Head-to-Head
- Any mode where a non-consenting human is the opposing player

## Safety controls

The pipeline disarms automatically when:

1. An online-mode UI element is detected on screen.
2. The capture stream stalls for longer than `abort_on_capture_loss_ms`.
3. The game leaves an active play (menu/cutscene detection).
4. The user presses the deadman hotkey (default `F12`).

The Titan Two GPC script passes raw controller input through at all times.
Aim assist is additive, clamped, and gated by the safety checks above.

## What this project is not

- Not a cheat. It does not give the user any advantage that the game itself
  does not already provide. The CPU's pitch placement, count, and difficulty
  scaling are unchanged.
- Not anti-cheat evasion. There is no code that attempts to hide its presence
  from any anti-cheat system, and the system refuses to operate against one.
- Not network spoofing. The pipeline does not touch the network stack.
- Not a general-purpose aimbot. It is specifically engineered for one game's
  Zone-hitting and Pinpoint-pitching mechanics, and refuses to run otherwise.

## License coupling

These scope restrictions are not aspirational. They are written into the
[LICENSE](LICENSE) as an additional condition. Removing the online-detect
safety code, or running the system in any online context, terminates the
grant.
