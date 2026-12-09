
    

    create  table
      "lakehouse"."main"."stg_bengaluru_traffic__dbt_tmp"
  
    
    as (
      WITH raw_events AS (
    SELECT *
    FROM read_parquet('s3://lakehouse/bronze/trips/*.parquet')
),

cleaned AS (
    SELECT
        CAST(event_time_ist AS TIMESTAMP) AS event_time_ist,
        CAST(zone_id AS INTEGER) AS zone_id,
        TRIM(zone_name) AS zone_name,
        CAST(lat AS DOUBLE) AS lat,
        CAST(lon AS DOUBLE) AS lon,
        CAST(current_speed_kmh AS DOUBLE) AS current_speed_kmh,
        CAST(free_flow_speed_kmh AS DOUBLE) AS free_flow_speed_kmh,
        CAST(current_travel_time_sec AS INTEGER) AS current_travel_time_sec,
        CAST(free_flow_travel_time_sec AS INTEGER) AS free_flow_travel_time_sec,
        CAST(confidence AS DOUBLE) AS confidence,
        CAST(speed_ratio AS DOUBLE) AS speed_ratio,
        CAST(temp_c AS DOUBLE) AS temp_c,
        CAST(rain_mm AS DOUBLE) AS rain_mm
    FROM raw_events
    WHERE free_flow_speed_kmh > 0
      AND current_speed_kmh >= 0
      AND zone_id IS NOT NULL
),

deduplicated AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY zone_id, event_time_ist
            ORDER BY confidence DESC
        ) AS rn
    FROM cleaned
)

SELECT
    event_time_ist,
    zone_id,
    zone_name,
    lat,
    lon,
    current_speed_kmh,
    free_flow_speed_kmh,
    current_travel_time_sec,
    free_flow_travel_time_sec,
    GREATEST(current_travel_time_sec - free_flow_travel_time_sec, 0) AS delay_sec,
    confidence,
    speed_ratio,
    ROUND(GREATEST(1.0 - speed_ratio, 0.0), 3) AS congestion_index,
    temp_c,
    rain_mm
FROM deduplicated
WHERE rn = 1
    );
    
  