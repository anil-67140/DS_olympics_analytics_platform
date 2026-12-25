-- name: medal_table
-- A team medal counts once, not once per player.
WITH medals AS (
    SELECT DISTINCT Games, Year, Season, Event, NOC, Medal FROM athletes WHERE won = 1
)
SELECT NOC,
       COUNT(*) FILTER (WHERE Medal = 'Gold')   AS gold,
       COUNT(*) FILTER (WHERE Medal = 'Silver') AS silver,
       COUNT(*) FILTER (WHERE Medal = 'Bronze') AS bronze,
       COUNT(*)                                 AS total,
       RANK() OVER (ORDER BY COUNT(*) DESC)     AS position
FROM medals
WHERE Season = $season AND Year BETWEEN $first AND $last
GROUP BY NOC
ORDER BY total DESC, gold DESC
LIMIT 15;

-- name: participation
SELECT Year,
       COUNT(DISTINCT ID)    AS athletes,
       COUNT(DISTINCT NOC)   AS nations,
       COUNT(DISTINCT Event) AS events,
       100.0 * COUNT(DISTINCT ID) FILTER (WHERE Sex = 'F') / COUNT(DISTINCT ID) AS women_pct
FROM athletes
WHERE Season = $season AND Year BETWEEN $first AND $last
GROUP BY Year
ORDER BY Year;
