# Damage per Hit Formula

## Formula

$$
\text{Final} = \text{Base} \times (1 + B + 0.10 \cdot \text{Spec}) \times \left(1 + \frac{S}{250}\right)
$$

| Symbol | Meaning |
|---|---|
| Base | Weapon base damage (min or max) |
| $B$ | Damage Buff from Commando or CQB Gear |
| Spec | Weapon Specialization (1 if active, 0 if not) |
| $S$ | Combat stat after gear buff (ranged or melee) |

Improvised weapons use a different stat multiplier, see [Improvised Weapons](#improvised-weapons).

- Ranged and melee combat play the same part in the formula.
- $S$ is not the +% combat boost from gear, it is the raw survivor combat stat displayed in the survivor menu
- Each point of $S$ adds +0.4% to the stat multiplier, or +1% for every 2.5 points.
- Weapon Specialization is a +10% damage buff that adds to the other damage buffs. It does not multiply on top of them.

## Improvised Weapons

Improvised weapons also use the survivor's Improvised Combat stat. This works the same for ranged and melee improvised weapons. On all other weapons the Improvised Combat stat has no effect.

$$
\text{Final} = \text{Base} \times (1 + B + 0.10 \cdot \text{Spec}) \times \left(1 + \frac{S}{250} \times \frac{I_{\text{base}}}{10}\right)
\qquad
I_{\text{base}} = \frac{I}{1 + \text{Morale}}
$$

| Symbol | Meaning |
|---|---|
| $S$ | Ranged or Melee Combat Stat, after gear |
| $I$ | Improvised Combat Stat, as shown |
| $I_{\text{base}}$ | Improvised Combat Stat before morale |
| Morale | Morale boost (24% = 0.24) |

## Calculating $S$

This was measured with Ranged Combat and Commando Gear. Melee Combat with CQB Gear probably works the same way, but has not been checked.

$$
S = S_{\text{base}} \times (1 + \text{Morale}) \times (1 + \text{Clothing} + \text{C})
$$

| Symbol | Meaning |
|---|---|
| $S_{\text{base}}$ | Survivor's Ranged Combat before morale, clothing and gear |
| Morale | Morale boost (22% = 0.22) |
| Clothing | Total Ranged Combat % from clothing (15% = 0.15) |
| C | Total Combat % from Commando or CQB Gear (111.09% = 1.1109) |

Clothing and Commando Gear percentages are added together. Morale multiplies on top of that total.

**Example:** 100 base Ranged Combat, +20% morale, +20% clothing and +100% Ranged Combat from Commando Gear.

| Step | Calculation | Ranged Combat |
|---|---|---|
| Base | | 100 |
| With morale | 100 × 1.20 | 120 |
| With morale and clothing | 120 × (1 + 0.20) | 144 |
| $S$ after gear | 120 × (1 + 0.20 + 1.00) | 264 |

The Ranged Combat shown in the survivor menu before equipping gear already includes morale and clothing. To get the base stat, divide it by (1 + Morale) × (1 + Clothing).

## Ranged/Melee Combat % Gear Scaling

Ranged/Melee Combat % adds a percentage of the survivor's stat after morale (clothing is not included), so the same commando/CQB gear is more useful on a survivor with higher ranged/melee combat.

For a +10% Ranged Combat buff:

| Ranged Combat (with morale, no clothing) | Bonus Ranged Combat | Damage increase |
|---|---|---|
| 10 | +1 point | +0.38% |
| 50 | +5 points | +1.67% |
| 100 | +10 points | +2.86% |
| 200 | +20 points | +4.44% |
| 500 (not feasible) | +50 points | +6.67% |

## Truncation

The game appears to truncate the numbers it displays: it drops the decimals instead of rounding to the nearest whole number, so 96.99 shows as 96. The full decimal value is still used in the damage calculation.

$$
\text{Shown} = \lfloor \text{True value} \rfloor
$$

A shown value of 96 can therefore be anything from 96 up to just under 97. The base stat also seems to have one decimal place, which narrows down the possibilities.

**Example:** a survivor shows 96 Ranged Combat with a +22% morale boost and no clothing boost, then equips gear with +111.09% Ranged Combat.

| Step | Lowest | Highest |
|---|---|---|
| Base stat that shows as 96 | 78.7 | 79.5 |
| With morale (× 1.22) | 96.01 | 96.99 |
| $S$ after gear (× 2.1109) | 202.68 | 204.74 |
| $S$ shown in game | 202 | 204 |

Weapon damage works the same way: if the weapon has its own +Damage %, the damage shown already includes it and is truncated.

Truncation hides less than 1 point of weapon damage, but the formula multiplies that missing amount by about 3 at typical buffs. This is how the final damage can end up 2–3 higher than the formula predicts from the shown numbers.

## Repo Structure

```
dzr-damage-regression/
├── README.md                 this file
├── gear-chart.html           interactive damage chart for commando and CQB gear, regular or improvised weapons (open in a browser)
├── damage_regression.py      trains the regression and prints the results
├── requirements.txt          Python packages needed to run the script
├── commando-raw-data.csv     recorded hits, ranged weapons
├── cqb-raw-data.csv          recorded hits, melee weapons
└── venv/                     Python environment (created during setup)
```

## How to Run

Run all commands from the project folder, `dzr-damage-regression`.

**First time only:** create the environment and install the packages.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Every time:**

```bash
source venv/bin/activate
python damage_regression.py
```

## Dataset Columns

`commando-raw-data.csv` and `cqb-raw-data.csv` have one row per weapon and survivor setup. Copy every number as the game shows it.

| Column | What to enter |
|---|---|
| Base Min Dmg, Base Max Dmg | Damage shown on the weapon |
| Damage Buff (+%) | Total damage buff from gear (61.97 = +61.97%) |
| Ranged Combat / Melee Combat | Survivor's stat with gear on: ranged in the commando file, melee in the CQB file |
| Improvised Combat | Survivor's stat with gear on. Blank if the weapon is not improvised |
| Weapon Specialization | 1 if the survivor has the +10% for this weapon, otherwise 0 |
| Improvised | 1 if the weapon is classified as improvised, otherwise 0 |
| Morale (+%) | 24 = +24%. Blank if the weapon is not improvised |
| Final Min Dmg, Final Max Dmg | Damage per hit shown in game |
| Notes | Anything, ignored by the script |

## Regression Results

- The regression learns a stat constant of 1/249, a specialization bonus of 10.1% and an improvised constant of 1/9.95. The formulas above use the rounded values: 1/250, 10% and 1/10.
- With the rounded values, the formula comes out about 0.2% low on average, usually by less than 3 damage and by up to 8 on the biggest hits. This is due to the game truncating all stats it displays (see [Truncation](#truncation)).
