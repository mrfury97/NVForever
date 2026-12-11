# Nipton: where Vulpes greets the player, and Recon the Nipton Town Hall

Issue #7010 (player report): Keep Your Eyes on the Prize's first objective ticks when Vulpes
Inculta greets the player, before the player has been to the town hall. This note says what
the data does. Every fact below is [documented: FalloutNV.esm, read with `fnvtool esm decode`,
`fnvtool script decompile`, `fnvtool dialogue lines --info` and `fnvtool ai show`] unless
tagged otherwise.

## 1. The objective

- Quest vMojaveGhost (QUST 0x00144124, "Keep Your Eyes on the Prize"). Stage 10's result
  script shows objective 10, "Recon the Nipton Town Hall for Ranger Ghost.", whose target is
  XMarker 0x00144B8A, placed at (-33142, -91434, 6804) in WastelandNV, in front of Nipton's
  town hall. Stage 20's result script completes objective 10 and shows objective 20, "Return
  to Ranger Ghost at Mojave Outpost."
- No trigger, quest script or distance check completes objective 10 by the player reaching
  that marker. The quest's own script (SCPT 0x00144123) has no blocks.
- What completes it:
  - Vulpes's greeting lines. The VNipton (0x00131E7C) GREETING lines spoken by
    VLegionaryVulpesInculta: INFO 0x0014F02C, 0x0014F02D, 0x0014F02E, 0x0013AC1A,
    0x0013AC1B, 0x00164AD4, 0x00164AD5, 0x00164AD6, 0x00164AD7 and 0x00164AD9. Each end
    script runs: if vMojaveGhost's stage is 10, `SetObjectiveCompleted vMojaveGhost 10 1`
    and `SetObjectiveDisplayed vMojaveGhost 20 1`. The stage stays 10. Most of them also
    run `SetStage vNiptonVulpes 10`.
  - Stage 20, set by the OnDeath blocks of Vulpes's scripts (SCPT 0x00137A14, 0x00162CAC,
    0x00165AF1) and by two lines that give the Mark of Caesar (INFO 0x0015B7A4, 0x00131F74).
- Boxcars' lines (INFO 0x001349B2, 0x001349B4, 0x001349AE) show objective 20 without
  completing objective 10.

So the objective is completed by meeting Vulpes, not by reaching the building. Its words,
"Recon the Nipton Town Hall", are the quest's own text.

## 2. Where Vulpes greets the player

The Nipton scene runs from VNiptonCodeBox (REFR 0x0016B097, base vNiptonCodeHolder, SCPT
0x0016B08D). The script's variables used below, by index: 5 bVulpesTalks,
10 bVulpesTrigger, 11 iVulpesAppears, 12 iVulpesLeaves.

1. Entering any vNiptonShowVulpesTrigger01 box (base 0x0016B090, SCPT 0x0016B08F; references
   0x0016B0AC on the south road, about 2,200 units short of the objective marker, and
   0x00171B8C, 0x00171B8D, 0x00171B8E on the other approaches) sets bVulpesTrigger.
2. With bVulpesTrigger set, once the player is within 2,500 units of VNiptonVulpesMeet01
   (XMarkerHeading 0x0013BF67, 545 units south of the objective marker), the code box
   enables Vulpes (0x0013BF5B; or 0x001547C2 when global 0x001599CC is 2 or 3) and gives him
   and the legionaries their walk out (package vNiptonVulpesTravel 0x0013BF76 to
   VNiptonVulpesMeet01). When all have been sent, iVulpesAppears is 2.
3. With iVulpesAppears 2, once the player is within 600 units of XMarker 0x0016B095 (at
   (-33155, -91760, 6785), 327 units from the objective marker), the code box adds
   vNiptonVulpesDialogueForce (PACK 0x0016B119) to Vulpes and sets bVulpesTalks. That
   Dialogue package targets the player, and its conditions want GetDistance to the player
   under 2,000, bVulpesTalks 1 and iVulpesLeaves under 1. The same package is second on
   Vulpes's own package list with the same conditions, so it cannot run before bVulpesTalks
   either.
4. The package's end script sets iVulpesLeaves to 1, and the Legion leaves.

So the forced greeting starts with the player at most about 930 units (600 + 327) from the
objective's marker, in front of the town hall. A player who walks up to Vulpes and talks to
him first, at the meeting point 545 units from the marker, gets the same greeting lines.
Either way the objective ticks there, before the player goes into the building. NVForever
runs these records as written. The smoke scenario `nipton-vulpes-recon-objective` checks
that the greeting does not start from the south road's trigger, and that it starts at
0x0016B095 and completes the objective. In its first run, Vulpes was enabled and walked to
the meeting point as the player reached the south road's trigger, and he did not greet for
the 27 s the player stayed there. Once the player was at 0x0016B095, his Dialogue package
started the conversation in the same frame. Its GREETING line 0x0013AC1B completed
objective 10 at the line's end, and the stage stayed 10 [observed: smoke run, 2026-12-10].

Whether the original's greeting starts at the same place, and whether the objective ticks
on it, is observer check 7010-nipton-vulpes-greeting-objective. Until that is answered the
claim that the original behaves this way is [hypothesis], read from its data.
