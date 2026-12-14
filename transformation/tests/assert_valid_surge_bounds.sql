SELECT
    event_time_ist,
    zone_id,
    surge_multiplier,
    congestion_index
FROM {{ ref('fct_zone_surge_features') }}
WHERE surge_multiplier < 1.0
   OR surge_multiplier > 2.5
   OR congestion_index < 0.0
   OR congestion_index > 1.0