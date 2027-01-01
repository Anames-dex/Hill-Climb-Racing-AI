# Hill Climb Racing: Vehicle Mechanics & Visual Notes

Reference for the Android bridge's vehicle-agnostic vision and future per-vehicle action extensions.

## Control Mapping (All Vehicles)
- **Gas (right pedal):** Forward drive on ground; pitches nose **up** (backflip) while airborne.
- **Brake (left pedal):** Reverse/brake on ground; pitches nose **down** (frontflip) while airborne.
- **Coast (neither):** Freewheel / preserve momentum.
- **Dual-pedal (Gas + Brake held together):** Triggers built-in thrusters or secondary mechanics on special vehicles (e.g., **Moonlander** thrusters).

## Common HCR1 Vehicles (Shape / Color / Mechanics)
| Vehicle | Typical Silhouette / Color | Key Driving / Special Notes |
| :--- | :--- | :--- |
| **Hill Climber (Jeep)** | Red open-top jeep, roll antenna | Balanced starter; detected directly by red chassis or sky-contrast fallback. |
| **Motocross Bike** | Blue/white dirt bike | Light & twitchy air rotation; strong flip potential, easy to neck-flip if holding Gas too long. |
| **Monster Truck** | Oversized tires, high chassis | High ground clearance; climbs bumps easily, slower acceleration. |
| **Tractor** | Large rear wheel, small front | High torque, slow top speed; easy to tip backwards on steep climbs. |
| **Race Car** | Low, sleek chassis | Very fast with high downforce; bottom-out prone on rough terrain. |
| **Rally Car** | Compact rally body | High speed, tight suspension, strong on Highway/Mountain. |
| **Tank** | Dark olive/gray treads | Extremely stable and slow; rarely flips, heavy fuel burn. |
| **Moonlander** | White/gray lunar pod | **Thrusters** activated by holding Gas + Brake; drains fuel quickly while flying. |
| **Hovercraft** | Flat hull + rear fan | Glides smoothly over water/gaps; low grip on steep hills. |
| **Dune Buggy** | Tubular frame + rear engine | Great hill climber with strong rear traction and stable roll cage. |
| **Dragster** | Very long wheelbase | Extreme acceleration; long nose catches hills if not pitched carefully. |
| **Snowmobile** | Front skis + rear track | High grip on snow/ice, sluggish air control. |
| **Super Offroad / Trophy Truck** | Tall suspension travel | Absorbs big landings; rewards controlled throttle over bumps. |

## How `vision.rs` Handles Different Vehicles
- **Red chassis tracker** runs first (exact centroid + principal pitch axis for Jeep and other red vehicles).
- **Sky-contrast fallback** automatically kicks in when fewer than 20 red pixels are found, tracking any non-sky silhouette hovering above the terrain edge (blue, yellow, dark, white, or newly added Android vehicles).
- **Shared HUD signals** (`fuel_ratio`, `rpm_norm`, `boost_norm`, `coin_ahead_x/y`, `checkpoint_progress`) are identical across all vehicles and maps.
