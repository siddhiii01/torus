# Lookup tables (public data only)

Never put customer or document data here.

- `india_states_uts.txt`: closed list of states and union territories.
- `india_state_aliases.csv`: former/alternative names (`alias,official`).
- `india_post_pincodes.csv`: **India Post PIN master. Not committed until a human
  supplies it** (public dataset from India Post / data.gov.in). UTF-8 CSV with a
  header: `pincode,office,district,state`. One row per post office; `state` must
  be in the closed list or an alias. While the file is missing, the PIN lookup
  validators fail closed (`lookup_unavailable`), so no PIN can be `confirmed`.
- `india_std_codes.csv`: STD codes of large cities whose landline numbers have
  eight digits (`city,std_code`). Used only when a landline was read without a
  code; the cell always needs review.
- `india_big_cities.csv`: written names and short forms of cities whose own PIN
  codes share three first digits (`word,city,state,pin_prefix`).
- `india_pin_states.csv`: state of the first two or three PIN digits. An empty state
  means that two states share them, so nothing is worked out.
- `india_districts.csv`: districts by state (`district,state`), with the names as
  banks usually write them. Typed in by hand, not an official download; districts
  formed in recent years may be missing. Used to tell a district from a town.
