# Climate optimizer

Decides when the AC units and heaters of an apartment run, so that heating (or cooling) costs as little as possible for the comfort you ask for. It learns how the apartment holds and loses heat from Home Assistant's history, plans the next 12 to 36 hours against the electricity prices and the weather forecast, and tells each [proxy climate](https://github.com/Irame/ha-proxy-climate) entity in `auto` mode what to do, once a minute.

It runs as a container next to Home Assistant, with its own web page for the plan, the history, the comfort settings and the model.

## How it decides

**The model.** Every room is three heat stores: its air (what the thermometer reads), its surfaces and furniture (charged within hours), and the structure behind them (walls and floors: days). Rooms exchange heat through their air. Losses go to the outside and to the neighbours; sun comes in through the facades; open windows and doors add losses. Each AC unit delivers a learned amount of heat per fan level, a little less the colder it is outside, and all units share one outdoor unit. Its electricity is learned from the phase: a base whenever it runs at all, the heat over an efficiency that follows the temperatures, an extra that grows with the square of the total at high load, an electric limit where the power stops rising however much the units ask, and a little energy for every start (the spike on the phase when the outdoor unit comes on). After coming on, a unit blows little heat for a few minutes, longer when the outdoor unit has to start with it than when it joins one running: both are learned (4 and 0.7 minutes in one apartment), and the plan counts the heat missed. Low load is dear by the base, high load by the extra; the plan bundles heating where it can, and plans no more heat than the limit allows, nor more than the outdoor unit makes for all units together: its datasheet's maximum heating capacity at +7 °C (Settings, Outside & power; 7 kW without), less as it gets colder, as each unit's. That one is not learned, the runs seldom ask for it all; given, the model reckons the heat the units gave with it too. The numbers are fitted every night to the recorded temperatures, unit states, plug and phase power, and checked on the latest days, held back from the fit. Once checked, the model learns once more from every day, the latest included, and that one plans, unless it predicts the other days clearly worse or a number halves or doubles (a room's heat store or loss, a unit's heat at a fan level, the efficiency, the outdoor unit's base or limit), which points to odd recent data; the checked model plans then. The outdoor unit's limit starts just above where the phase levels off with several units running, not at the highest reading: an energy meter catches every kettle on that phase too. Two weeks of history cannot tell every number apart (a bigger heat store or a smaller loss look much alike for a while), so the fit leans on what a typical apartment is like and lets the data move away from it where it clearly says so; the units' heat per fan level comes from the phase measurement. Temperatures alone tell only how much a room warms per kWh, not whether that is little heat in a small room or much in a big one: give each room's floor area and ceiling height, and each AC unit's rated heating capacity (its datasheet's, at +7 °C), in Settings, Rooms & units, and the fit starts from those and keeps nearer to them (a big room with a high ceiling holds more heat; the top fan level starts at the rating, the lower ones below it). A thermometer that stands still for hours counts as having stopped reporting. Sunny days teach the model about sun; until it has seen a few, it predicts them too cool.

**Correcting the plans.** No model fits a room exactly: a thermometer in the warm air of a unit, a room that cools faster than its numbers say. So every five minutes the model is run again over the last hour, from where each room was, with what the units really did, the weather as it was and the windows as they were, and held against what the thermometers say now. What it keeps missing a room by goes into the plans as heat that room gains or loses beyond the model (no more than moves the room 0.6 K in an hour, at most 0.5 kW, either way; taken up within a couple of hours, fading by half in a day once the misses stop; not over an hour with a window open). What was planned or decided meanwhile plays no part: a comfort temperature raised, a run by a button, a rule changed, a proxy off. A room the model kept ending 0.3 K too warm is then planned with that much more heat, and stays where the plan wants it on average, not just at the peaks. The Model page shows each room's miss and correction, the overview the correction on each room's card ("corrected −150 W": the room loses that much more than the model knows); Settings can switch it off. Switched off, it is still learned, so that the plans get it as it is now once it is switched on again; one not moved for a while (the optimizer stopped) has faded as it would have meanwhile.

**The plan.** Every five minutes, a while before each five-minute mark, the optimizer minimises, over the horizon of known prices:

> electricity × price + comfort cost of every room + compressor starts + the value of heat missing at the end

(heat missing at the end: below what each room's comfort function asks for then, so a room in frost protection at the end of the plan, an office over the weekend, is not stocked up)

subject to the model, each unit's lowest and highest fan level, the outdoor unit's shared capacity, minimum run and pause times (the outdoor unit's, 15 and 10 minutes by default, within which the indoor units may take turns; each indoor unit's own, 5 and 5; the heaters' own, 1 minute), the starts' wear (0.03 € a start of the outdoor unit, 0.01 € of an indoor unit; a heater's start costs nothing), and the times a unit must not run. It is a mixed-integer linear programme, solved with HiGHS. Each solve starts from the plan before, moved on five minutes, and stops once its plan has not improved for 10 seconds (Settings): the solver finds its plan early and would spend the rest of its time proving none better, which it often cannot within the 1 % asked before its time limit. How long before the mark a plan starts follows how long plans take: as long as the slower ones of late, and half as much again plus half a minute (one minute at least, four and a half at most), so that the plan is done when the step it decides begins and decides on readings as fresh as can be; Settings can fix it instead. Units switch at the five-minute marks, as the plan made before the mark has it: the next plan leaves the step under way as it runs, and counts minimum runs and pauses from what it last told the proxies (their own state can lag behind). A thermometer that stops reporting is planned from its last reading. The plan heats ahead of expensive hours, lets rooms drift where a deviation costs less than the electricity saved, and keeps compressor starts few.

**Comfort costs.** Being off the comfort temperature costs money, per kelvin and hour, separately for too cold and too warm: a deadband that costs nothing, a linear and a quadratic part, and a limit that is not crossed unless it can't be helped. Four functions come predefined (standard, relaxed, strict, frost protection); any number can be added. The comfort temperature itself is the proxy's target temperature.

**Schedules.** Rules switch a room to another function, move its comfort temperature, keep units off, limit their fan level (at most 1: only the two quietest levels, for quiet nights), or keep airing from being suggested, at times that recur by an iCalendar rule. "Every other week, Monday to Thursday, 18:00 to 23:00" is weekly, every 2 weeks, those days, from 18:00 to 23:00. Rules have priorities. Events in a Home Assistant calendar override them for single occasions, by their title:

| Title | Effect |
|---|---|
| `Wohnzimmer: Relaxed` | the living room uses the relaxed function |
| `Schlafzimmer: aus` | the bedroom's units stay off |
| `Alle: +1` | every comfort temperature 1 K higher |
| `Lüften: aus` | no airing suggested then |
| `Wohnzimmer: 23 °C` | the living room at 23 °C from the event's start to its end, heated ahead |
| `Schlafzimmer: Stufe 1` | the bedroom's unit at fan level 1 at most (`leise`: the quietest only) |

Rooms match by their name, their id, the usual German names (Büro, Schlafzimmer, Wohnzimmer, Küche, Bad, Flur) or names given per room in Settings; functions by name, id, or Normal, Entspannt, Streng, Frostschutz. The comfort page shows the next two weeks with the calendar's events in them, lists each event with what was made of it, and reloads the calendar on request.

**Airing.** Switched on in Comfort & schedules, the plan also says when to air the whole apartment: every room with window sensors at once (rooms can be left out there: a bathroom aired after a shower, say; its window, open, still lets heat out and keeps its heater off, but it is not opened with the others, nor its heater held off for them), for 10 minutes by default, once a day or more, a few hours apart. It reckons each candidate time (on the hour and half hour) the way an open window shows in the model, with the units in those rooms off meanwhile (and no comfort cost while aired and for half an hour after: the dip is the point, and heating up beforehand would only go out of the window), and takes the one where the heat let out and heated back costs least, or, when the rooms are warmer than wanted or the plan cools, where the outside air helps most. A "No airing" rule (22:00 to 07:00 to start with) or a `Lüften: aus` event keeps it from those times. An airing already done today is seen at the window sensors: windows open in at least half the rooms aired for at least half the duration. The next suggestion goes to Home Assistant as `sensor.climate_optimizer_airing`, a timestamp with `end`, `extra_cost_eur` and `rooms` as attributes, for a notification:

```yaml
triggers:
  - trigger: time
    at: sensor.climate_optimizer_airing
actions:
  - action: notify.mobile_app_phone
    data:
      message: "Time to air, for {{ state_attr('sensor.climate_optimizer_airing', 'duration_min') | int }} minutes"
```

To offer "not now" and "not today" from the notification itself, give it actions and send them back to the optimizer (`POST /api/airing/skip` with `"skip": "2h"`, `"today"`, or `""` to suggest again; the dashboard's Airing tile has the same buttons):

```yaml
rest_command:
  climate_airing_skip:
    url: http://<host>:8099/api/airing/skip
    method: POST
    content_type: application/json
    payload: '{"skip": "{{ skip }}"}'

automation:
  - alias: Airing suggestion
    triggers:
      - trigger: time
        at: sensor.climate_optimizer_airing
    actions:
      - action: notify.mobile_app_phone
        data:
          title: Lüften
          message: "Jetzt {{ state_attr('sensor.climate_optimizer_airing', 'duration_min') | int }} Minuten lüften"
          data:
            tag: climate-airing
            actions:
              - action: AIRING_SKIP_2H
                title: In 2 Stunden
              - action: AIRING_SKIP_TODAY
                title: Heute nicht
  - alias: Airing skipped
    triggers:
      - trigger: event
        event_type: mobile_app_notification_action
        event_data: {action: AIRING_SKIP_2H}
        id: 2h
      - trigger: event
        event_type: mobile_app_notification_action
        event_data: {action: AIRING_SKIP_TODAY}
        id: today
    actions:
      - action: rest_command.climate_airing_skip
        data:
          skip: "{{ trigger.id }}"
```

Skipped for two hours, the plan suggests a later time today if one is allowed; skipped for today, it suggests again tomorrow. The sensor then shows the new time (the time trigger follows it), or `unknown` with `skipped_until`.

The sensor lives until Home Assistant restarts; the next plan, at most five minutes later, sets it again. Setting it takes a token of an administrator. Only the next day with an airing is decided exactly; later ones are a preview, planned again on their day.

**Opening the windows to cool.** With "Also open the windows to cool" (Comfort & schedules, Airing), the plan may have every room aired open for as long as the outside air does better than the units: on a summer evening and over night, until it is cool enough or the morning gets warm. It opens them as often as it pays, each opening priced for the bother (0.10 € by default), with the units in those rooms off meanwhile. A "No windows open to cool" rule keeps it from set times (`Lüften: aus` from both). Home Assistant gets `sensor.climate_optimizer_venting`, the time to open them, with `until`.

**Closing them.** `sensor.climate_optimizer_close_windows` says when open windows are best closed, whoever opened them: at the end of a suggested airing or venting (with why it ends then: the rooms are cool enough, it is hardly cooler outside, or longer would cost more than it saves); after the airing minutes when the plan heats (more only lets the heat out); at once when it cools and it is warmer outside than in. When the outside air helps, or there is nothing open, it is `unknown`. `POST /api/windows/later` with `{"minutes": 5}` puts it off; the dashboard has the button. A window closing has the plan made again within 15 seconds; an opened one counts once it has been open 2 minutes (Settings), so stepping onto the balcony changes nothing. In Home Assistant:

```yaml
rest_command:
  climate_windows_later:
    url: http://<host>:8099/api/windows/later
    method: POST
    content_type: application/json
    payload: '{"minutes": 5}'

automation:
  - alias: Open the windows to cool
    triggers:
      - trigger: time
        at: sensor.climate_optimizer_venting
    actions:
      - action: notify.mobile_app_phone
        data:
          title: Fenster auf
          message: "Zum Kühlen bis {{ as_timestamp(state_attr('sensor.climate_optimizer_venting', 'until')) | timestamp_custom('%H:%M') }}"
  - alias: Close the windows
    triggers:
      - trigger: time
        at: sensor.climate_optimizer_close_windows
    actions:
      - action: notify.mobile_app_phone
        data:
          title: Fenster zu
          message: "{{ state_attr('sensor.climate_optimizer_close_windows', 'rooms') | join(', ') }}: {{ state_attr('sensor.climate_optimizer_close_windows', 'reason') }}"
          data:
            tag: climate-close
            actions:
              - action: WINDOWS_LATER
                title: 5 Minuten länger
  - alias: Close the windows later
    triggers:
      - trigger: event
        event_type: mobile_app_notification_action
        event_data: {action: WINDOWS_LATER}
    actions:
      - action: rest_command.climate_windows_later
```

**Simple and Advanced.** The page starts simple: Settings shows what a setup needs (Home Assistant, the rooms' thermometers and windows, the proxies, outside, prices, how exactly to plan as one choice, Quick, Balanced or Thorough), the Model page its main figures, the Comfort page each comfort function in a sentence. "Advanced" in the header shows every setting and figure, among them the limits of overrides, how plans are corrected, fan level timing, training and defrost detection; the choice is kept per browser.

**Overrides.** Two kinds, from the dashboard (Override… and Run… on each card), from Home Assistant, or for a room also from the calendar (`Wohnzimmer: 23 °C`):

- *A room to a temperature*: as soon as it can, or by a time ("warm by 18:00", heated ahead when that is cheapest). Then back to the plan once reached, or held for a while or until a time. The target has its way: being under it costs more than electricity, at any price, and rule and calendar lockouts don't keep the room's units off meanwhile (an open window and a proxy that is off still do). One not reached in 12 hours is dropped.
- *A unit to run*: on at once for some minutes, whatever the temperature, then back to the plan, like a bathroom heater on a button for a quarter of an hour. The plan knows it is running, counts its heat and electricity, and has the rooms around it take that into account. Stopped by hand or at its end, the unit gets the plan's answer at once (off, unless the plan has it heating anyway), past the proxy's own minimum cycle; a heater goes off at once and stays off two minutes (Settings: "Heaters: off after a run"), so a button stops it like a switch.

Overrides are kept across restarts of the optimizer and of Home Assistant. The optimizer has the proxies concerned ask again at once (`homeassistant.update_entity`), so a run starts within a second; a proxy older than that asks at its next tick. Home Assistant sees each as a sensor: `sensor.climate_optimizer_override_<room>` (the target, or `off`) and `sensor.climate_optimizer_run_<unit>` (`on` or `off`, with `until`).

From Home Assistant, with `rest_command` (rooms and units by id, name, German name, or one of their entities, such as the proxy or the switch under it):

```yaml
rest_command:
  climate_run:  # a unit on for a while; pressed again, it stops
    url: http://<host>:8099/api/overrides
    method: POST
    content_type: application/json
    payload: '{"unit": "{{ unit }}", "run_min": {{ minutes | default(15) }}, "toggle": true}'
  climate_override:  # a room to a temperature; at: "18:00" for warm by then, hold_min: kept that long after
    url: http://<host>:8099/api/overrides
    method: POST
    content_type: application/json
    payload: '{"zone": "{{ zone }}", "target": {{ target }}, "at": "{{ at | default("") }}", "hold_min": {{ hold_min | default(0) }}}'
  climate_override_cancel:
    url: "http://<host>:8099/api/overrides?zone={{ zone }}"
    method: DELETE
  climate_run_cancel:  # a run stopped, whatever it was
    url: "http://<host>:8099/api/overrides?unit={{ unit }}"
    method: DELETE
```

With an API token set, add `headers: {Authorization: !secret climate_optimizer_auth}` with `Bearer <token>` in the secret. A button in the bathroom, here a Shelly's button event, then needs only:

```yaml
triggers:
  - trigger: state
    entity_id: event.bad_h_t_button  # or the device trigger of the button
actions:
  - action: rest_command.climate_run
    data: {unit: bath, minutes: 15}
```

The proxy stays in `auto` throughout; no need to switch it off and the heater on by hand, and no timer that a restart could lose.

Either kind can cap the fan level meanwhile ("Fan level at most" in the dialogs, `"max_level": 1` or the level's name in the payload): the plan and the proxy keep the unit, or the room's units, no higher.

A target holds in the plan only until the room should get there (where the last plan has it reach the target), a quarter of an hour more and as long as it is to be held after; after that the plan has the room back on its rules. Each plan, five minutes on, holds it longer should it take longer.

**Away.** "Away…" on the overview puts every room in one comfort function (frost protection by default) until a time: no airing is suggested meanwhile, rules and calendar wait, an override asked for meanwhile still holds, and the plan has the rooms warm again by the time you are back. "I'm back" ends it at once. From Home Assistant, a presence automation say:

```yaml
rest_command:
  climate_away:  # until: "18:00", an ISO date and time, or hours/days instead
    url: http://<host>:8099/api/away
    method: POST
    content_type: application/json
    payload: '{"function": "{{ function | default("frost") }}", "hours": {{ hours | default(24) }}}'
  climate_back:
    url: http://<host>:8099/api/away
    method: DELETE
```

**Fan levels.** The plan gives each unit a heat output for the current five minutes. A fan level delivers fixed heat, so a target between two levels is met by alternating between them minute by minute.

**Heating or cooling.** All AC units share one outdoor unit, so they run in the same mode. When rooms would drift too warm and it gets warm enough outside, cooling is planned too and the cheaper plan wins.

**Defrosting.** In the cold the outdoor unit melts the frost off its coil every so often, and the rooms get no heat meanwhile. The Model page lists what the phase shows of it over the last two weeks, by outside temperature: a run's draw falling to a fraction for a few minutes and coming back, and, right after the units stop, the draw rising again to a few hundred watts for two or three minutes before it rests (a unit that runs on draws more; a load that comes on as the units stop does not fall back). With another load on the phase (a car charging, the oven) the phase falls only by the unit's part: such a fall counts where it comes from a steady draw (not a start-up still climbing, nor a unit already easing off) and the outdoor unit's own thermometer warms with it, as melting the coil warms the air at it; where that thermometer stays put, a fall to a fraction is not counted either (a unit easing off far). The charts on the overview and the History page shade each one found, and say so when you point at it.

**Frost and the next defrost.** From the defrosts found the optimizer learns how fast frost grows on the outdoor unit's coil, and charts it on the overview and the History page as a share: at 100 % the unit defrosts. While the unit heats, its coil runs some kelvin colder than the air; below 0 °C there, the water in the air freezes on it, the faster the damper the air and the closer to 0 °C (cold dry air carries little water). Off and above 0 °C outside, the frost melts. Each defrost found clears it. Ahead, it grows with the plan's runs and the forecast, and where it reaches 100 % the charts shade a defrost to be expected. What it learns (how cold the coil runs, how fast frost grows, how fast it melts) is fitted anew with the nightly training, once at least five defrosts were found, and the Model page says what it comes to: after how many minutes of running the unit defrosts at a few outside temperatures, and how close the defrosts found came to that. The humidity comes from the weather entity, or from a hygrometer outside if you set one (Settings → Outside & power), which knows the air at the unit better. The defrost right after the units stop is not foretold: after some stops it comes, after most not. It clears the frost too, but a run before it in which the frost would have reached 100 % with no defrost counts against what is learned, as any such run does. For now the plans do not count on the defrosts foretold; they only show them.

## Running it

```sh
cp docker-compose.example.yml docker-compose.yml   # set HA_URL, and HA_TOKEN in .env
docker compose up -d --build
```

Then open `http://<host>:8099`:

1. **Settings:** check the Home Assistant connection. For every room, choose the thermometer and the window or door sensors (any room can have them: a room's first one has the model reckon with its windows, from the next training with what it learned of them), and tick where its windows face: the model then looks for sun only from there, which it learns much sooner. For every room its floor area and ceiling height, if you know them. For every unit, choose its proxy entity and the device under it, plus the fan modes quietest first, and an AC unit's rated heating capacity from its datasheet. Then set the outdoor thermometer (and the hygrometer beside it, if there is one: for the frost on the outdoor unit), the weather entity, the phase the outdoor unit hangs on and its maximum heating capacity from the datasheet (and loads on it that have a meter of their own: they are taken off it, so less noise is left), and the price source. For the phases, the car and the heater, an energy meter (kWh) is better than a power sensor where there is one: the power over each five minutes comes from the difference of its readings, which counts everything, while a power sensor's reports miss what happens between them. Save.
2. The optimizer backfills what Home Assistant's recorder has (10 days by default) and trains on it. This takes a minute or two. The **Model** page shows how well it predicts. It keeps the last ten trained models: if plans got worse after a training, **Use** an earlier one under *Earlier models*. It plans from the next plan on, and nightly training waits until you retrain by hand, so it stays until then. That is safer than going back to an older version of the optimizer: an older version reads newer settings (a rule kind it doesn't know) as invalid, and it keeps planning with the model it finds.
3. Point every proxy at the optimizer and set it to `auto`:

   ```yaml
   optimizer_url: http://<host>:8099
   auto_fallback: heat
   ```

4. The optimizer starts in **shadow mode**: it plans and shows what it would do, and the proxies keep their own thermostats. When the plans look right, switch shadow mode off in Settings.

**Home Assistant on the same machine**, as a container with `network_mode: host`: set `HA_URL: http://host.docker.internal:8123` and keep the `extra_hosts` entry from the example (on Linux, Docker defines that name only when asked). The proxies then reach the optimizer at `optimizer_url: http://127.0.0.1:8099`. Or run the optimizer with `network_mode: host` too (drop `ports:` and `extra_hosts:`), and use `http://127.0.0.1:8123` and `http://127.0.0.1:8099`.

Without Home Assistant, `DEMO=1` runs the optimizer against a simulated apartment with a week of history:

```sh
docker run --rm -p 8099:8099 -e DEMO=1 $(docker build -q .)
```

The container starts as root, hands its data directory to `PUID:PGID` (default `1000:1000`) and then runs as that user, so a `./data` directory that Docker created as root works as it is. With `user:` set in the compose file the container cannot change ownership; the directory must then already be writable for that user.

### On the phone

The page installs as an app: Chrome on Android offers **Install app** in its menu, Safari on an iPhone **Share → Add to Home Screen**. It opens full screen with its own icon; without a connection it opens all the same and says it cannot reach the optimizer (it shows nothing old as current).

Installing needs a secure connection. Over plain HTTP in the home network (`http://192.168.x.x:8099`), Chrome on Android only adds a shortcut that opens a browser tab. Three ways around that, the quickest first:

1. **Chrome on the phone only:** open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, enter the optimizer's address exactly as you open it (`http://192.168.1.20:8099`), set it to *Enabled* and restart Chrome. Then *Install app* works. Only that phone trusts the address; nothing else changes.
2. **Tailscale**, without a domain of your own: with Tailscale on the computer the optimizer runs on and on the phone, `tailscale serve --bg 8099` there gives it an HTTPS address with a valid certificate (`https://<computer>.<tailnet>.ts.net`, HTTPS certificates switched on in the Tailscale admin console). Open that and install; it works away from home too.
3. **A domain of your own:** a reverse proxy with a real certificate in front of port 8099, such as Caddy or Nginx Proxy Manager with Let's Encrypt's DNS challenge, which needs no port opened to the internet. A self-signed certificate is not enough: the phone must trust it.

Behind a proxy under a path (`https://example.org/climate/`) it works as well: the page asks for everything relative to where it is. With an API token set, the installed app asks for it once.

iPhones add the page to the home screen over plain HTTP too, full screen, only without the offline page.

The status bar at the top follows the phone's light or dark mode. The navigation bar at the bottom Chrome colours from the app as installed: dark (as the page in dark mode), so in light mode it can stay dark there until Chrome follows the theme (version 156 on, reportedly). A change to these colours reaches an installed app only once Chrome updates it (it checks now and then as the app opens), or at once by removing the app and installing it again.

### Electricity, expected and measured

The overview shows what the units draw, measured on the phase and the heaters' plugs and then as planned, above the price; the tooltip has what it costs an hour. The Energy page charts what the day's first plans expected the units to draw against what they drew: a column a day over a month, a month over a year, or a year each, with what it cost; tap a column for its figures, a month or a year to open it. Each finished day is kept once over (`GET /api/energy/bars?view=month|year|all&at=2026-12`), so the months and years stay after the recorded readings are pruned; on the first start with this version, the days still recorded are kept at once. Below, the last fortnight day by day, over the hours both have. The overview's Today tile has the same for the day so far.

Measured, the AC units drew the outdoor unit's phase while one of them runs and for 10 minutes after the last stops (the outdoor unit may melt its coil once more), less what that phase draws at that hour of the day with every unit off (other loads there); never more than the learned electric limit, once training saw the unit reach it (more than that is another load). With every unit off longer, nothing counts. The heaters count from their plugs. The History page's phase chart shows the phase as recorded and the units' part of it.

Both pages also chart the outdoor unit's efficiency (COP) as the model estimates it: where the AC units ran, or are to run in the plan, their heat over what the outdoor unit draws for it (its base while running and its loss at high load included, so a single unit at a low level shows a low COP), and, as a thin grey line throughout, the COP it would have making one usual heat (the median of the units' levels), to see how it goes with the weather. It is the trained model's, not a measurement: no heat is measured.

### Tariffs compared

The Energy page also puts what the household used over the last 14, 30 or 60 days (every phase measured: the outdoor unit's and the other phases) at the prices recorded for each quarter hour, against tariffs to compare: one price, or times with their own (a night rate, a cheaper weekend), each with a monthly fee. It shows what each costs a month, what that is per kWh with the fees in, and the difference to now. `GET /api/tariffs/compare?days=30` gives the same. It prices what was used as it was used: with a night rate the plan would heat more at night, with one price all day it would shift less.

### Diagnostics

**Download diagnostics** on the Model page writes one file with what the training reads: the recorded temperatures, unit states and power (numeric sensors as 5-minute means), the settings without the Home Assistant URL and tokens, the trained model and its report, and the last three days of plans. Without the page:

```sh
docker exec climate-optimizer python -m climate_optimizer.diagnostics --out /data/diagnostics.json.gz
```

The file is an export: Settings, "Load an export" reads it back in.

### Prices

- `tibber_prices`: the `tibber_prices.get_price` action of the Tibber Prices integration.
- `a sensor's attributes`: any sensor that lists coming prices in an attribute, such as Nord Pool, EPEX Spot or Tibber. Any list of entries with a start time and a price is understood. Cents are recognised.
- `a fixed tariff`: one price (€/kWh) at all hours, and optionally times with a price of their own, for a day and night rate or a cheaper weekend: 22:00 to 06:00 at the night price (a time ending before it starts runs past midnight, on the nights it starts), 00:00 to 24:00 on Sa and Su. Where times overlap, the later one in the list wins. With one price at all hours the plan has no cheap hours to heat ahead into, but still saves energy: it bundles heating, heats when the heat pump works best (in the warmer afternoon), and keeps rooms no warmer than wanted.

Beyond the known prices, the plan assumes the same price as 24 hours earlier. It plans at least 30 hours ahead (Settings), so its end, where it lets rooms cool because heat there is of no use to it any more, lies past the day it plans for.

### Security

The API and the page are open on the network unless an API token is set in Settings. With one set, proxies send it as `optimizer_token`, and the page asks for it once.

## For the proxies: `POST /api/v1/command`

The proxy sends its state (see the proxy's README). The answer:

```json
{"hvac_mode": "heat", "fan_level": 2, "valid_until": "2026-10-27T10:05:00+00:00", "reason": "heat 2.1 kW · 24.3 ct/kWh"}
```

`hvac_mode` is `heat`, `cool` or `off`, and `fan_level` indexes the proxy's `source_fan_modes`. The answer is valid for three minutes; after that the proxy falls back to its own thermostat. During a run override the answer also has `"force": true`: start now, past the proxy's own minimum cycle. In shadow mode, and for proxies the optimizer doesn't know, the answer is `{"follow": false}`.

The proxy's fan mode offset limits the levels: an offset of −1 caps the top level one lower, and +1 raises the lowest level by one.

A proxy with `power_control: setpoint` runs its levels as setpoints a few degrees past the AC's own reading instead of fan speeds (`setpoint_offsets`); give the unit as many levels in the layout as there are offsets. The optimizer reads the history accordingly: wherever the proxy reported a level like `+2 K`, that setpoint offset is the level, also after going back to fan speeds (a test for an evening stays a test); elsewhere it is the fan mode then; under setpoint control without the proxy's level, the gap between setpoint and the AC's reading. What a unit learns there is heat along the offsets: a run at +3 K with levels at +2 and +4 K counts half to each, and with other offsets set later, the heat learned is carried over to them, so nothing is lost. Other fan modes per level (`setpoint_fan_mode` as a list) or going over from fan speeds mean something else, so once there are three days under the new control, training (the nightly one included) uses only those days; until then it uses all of them, and the Model page says so.

The plan mostly reaches for the highest level (the outdoor unit's base makes little heat dear), so training rarely sees the lower ones, and after a change of control not at all. **Try every level** on the Model page (or `POST /api/model/explore` with `{"days": 3}`) has each AC unit run no higher than a level that takes turns every three hours, another one the next day at the same hour; the nightly training then learns what the lower levels give and draw.

## Development

```sh
pip install -e ".[test]"
pytest
DEMO=1 DATA_DIR=. python -m climate_optimizer   # data in ./demo-data
```

| Module | Contents |
|---|---|
| `climate_optimizer/model/` | the thermal model, the training grid, the fit, the synthetic apartment |
| `mpc.py` | the planning programme |
| `comfort.py` | comfort functions and rules |
| `dispatch.py` | fan levels minute by minute |
| `planner.py` | gathering inputs, planning, answering the proxies |
| `collector.py`, `ha.py`, `store.py` | the Home Assistant connection and the recorded history |
| `app.py`, `web/` | the API and the page |
