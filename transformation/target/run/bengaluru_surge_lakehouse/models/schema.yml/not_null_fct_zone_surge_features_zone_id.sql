
    
    select
      count(*) as failures,
      count(*) != 0 as should_warn,
      count(*) != 0 as should_error
    from (
      
    
  
    
    



select zone_id
from "lakehouse"."main"."fct_zone_surge_features"
where zone_id is null



  
  
      
    ) dbt_internal_test