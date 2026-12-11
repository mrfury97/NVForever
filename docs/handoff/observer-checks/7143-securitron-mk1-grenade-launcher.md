# When does a Securitron Mk I fire its grenade launcher?

Priority: P2
Needs: any save near open ground (the `nvfstrip` save works: Strip securitrons); tgm on; unattended; a short video or screenshots during each fight; combat log lines if the capture plugin records hits.
Spec: #7143; the answer goes into docs/design/combat-ai.md (creature weapon choice) and docs/spec-notes/creature-weapon-list.md

NVForever now: a creature with nothing in hand shoots with the first embedded gun it can use, equipped first, then in inventory order (`npc_combat::embedded_gun`); nothing there chooses by range or by combat style [observed: engine/nvforever/src/npc_combat.rs]. The Mk I securitrons carry `WeapNVSecuritronSubmachineGun` 0x0010A709 and `WeapNVSecuritronLauncher` 0x0010A70A, and their weapon list `EmbeddedWeapons` 0x0003A3F1 holds both [observed: FalloutNV.esm, `VSecuritronMk1TEMPLATE` 0x00158646 and `VStreetSecuritron` 0x00112643]. The Mk II template 0x00158647 carries the laser 0x0010A70B and shoulder missiles 0x0010BA90 and no launcher [observed]. The owner reports that in the original only upgraded (Mk II) securitrons launch explosives, and the Mk I does not use the grenade launcher [observed: owner, 2026-12-10, #7143].

In the original:

1. `player.placeatme 00158646 1` (`VSecuritronMk1TEMPLATE`), make it hostile (`prid` it, `startcombat player`), and fight it for 30 s at each of 200, 800 and 2000 units. Which weapon fires at each distance: SMG bursts, grenades or both?
2. The same with `00112643` (`VStreetSecuritron`, combat style `CSSecuritronStreet`) to see whether the combat style changes it (`CSSecuritron` is Ranged Only, `CSSecuritronStreet` has Weapon Restrictions None and range mult 0.2-1.2).
3. For comparison, `player.placeatme 00158647 1` (`VSecuritronMk2TEMPLATE`): laser and missiles, and at which distances?
4. On each one: `GetEquippedObject 5`, and `inv` (does the launcher and its ammo sit in the inventory?).

Report for each record and distance: which weapon fired, and the equipped weapon. If the Mk I never fires the launcher, say whether it has its ammo; if it fires grenades only at some distances, give the distances.
