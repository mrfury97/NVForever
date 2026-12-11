# Do spent Action Points, Health regeneration and a chem's timer stand still while the Pip-Boy is up?

Priority: P2
Needs: the observer, unattended; no particular save (outdoors, outside Hardcore, no fight)
Spec: #7009, [vats-mode.md](../../design/vats-mode.md) §7.2

Ours [design, issue #7009]: while the Pip-Boy (or any other menu, a conversation, a
loading screen) is up, game logic stands still even when the picture lives on
(`--menu-pause living`): the AP spent before it opened stays spent, active effects (a
chem's duration, a regeneration effect), radiation and needs do not move, and all go on
from where they were once it is down (`crate::pause::game_logic_held`, `Game::tick`). The
original's menus stopped script time and the world clock in a name menu [observed:
layer5-captures.md §10.1]; the AP bar, Health regeneration and effect timers inside the
Pip-Boy were not captured [hypothesis].

In the original, for each of the three, log every frame with the time passed (real and
`GetSecondsPassed`):

- **AP**: `player.DamageActorValue ActionPoints 60`, wait 1 s, open the Pip-Boy
  (`ShowPipBoy` or `TapKey` of the Pip-Boy key) for 10 s, then close it. Log
  `GetAV ActionPoints` before opening, in `MenuMode 1002/1003/1023` frames (if a script can
  read it there) and the first frames after closing. Report whether it rose in the menu
  and how much it rose in the second after closing.
- **Health regeneration**: with Rad Child at rads 450 (see observer check
  3471-rad-child-regeneration-rate) and Health damaged by 300, the same 10 s in the
  Pip-Boy; report Health before and after.
- **A chem's timer**: `player.CastImmediateOnSelf` of Buffout's effect (or eat one), note
  the seconds left shown on the Pip-Boy's Effects list on opening and after 10 s in it.
- If cheap: the same AP run in a container menu and in a conversation.

Report per item: the values before opening, in the menu and after closing, and whether
any changed while the menu was up.
