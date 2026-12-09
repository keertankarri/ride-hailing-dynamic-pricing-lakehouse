
    

    create  table
      "lakehouse"."main"."fct_zone_surge_features__dbt_tmp"
  
    
    as (
      WITH silver AS (
    SELECT * FROM "lakehouse"."main"."stg_bengaluru_traffic"
),

features AS (
    SELECT
        event_time_ist,
        zone_id,
        zone_name,
        lat,
        lon,
        EXTRACT(HOUR FROM event_time_ist) AS hour_of_day,
        EXTRACT(DOW FROM event_time_ist) AS day_of_week,
        CASE
            WHEN EXTRACT(HOUR FROM event_time_ist) IN (8, 9, 10, 17, 18, 19, 20) THEN 1
            ELSE 0
        END AS is_peak_hour,
        CASE WHEN rain_mm > 0 THEN 1 ELSE 0 END AS is_raining,
        current_speed_kmh,
        free_flow_speed_kmh,
        delay_sec,
        speed_ratio,
        congestion_index,
        temp_c,
        rain_mm,
        LAG(speed_ratio, 1) OVER (
            PARTITION BY zone_id
            ORDER BY event_time_ist
        ) AS prev_speed_ratio,
        AVG(congestion_index) OVER (
            PARTITION BY zone_id
            ORDER BY event_time_ist
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        ) AS rolling_congestion_4w
    FROM silver
)

SELECT
    *,
    ROUND(
        LEAST(
            2.5,
            GREATEST(
                1.0,
                1.0
                + (congestion_index * 1.2)
                + (CASE WHEN rain_mm > 0 THEN 0.25 ELSE 0.0 END)
                + (CASE WHEN is_peak_hour = 1 THEN 0.15 ELSE 0.0 END)
            )
        ),
        2
    ) AS surge_multiplier
FROM features
    );
    
  