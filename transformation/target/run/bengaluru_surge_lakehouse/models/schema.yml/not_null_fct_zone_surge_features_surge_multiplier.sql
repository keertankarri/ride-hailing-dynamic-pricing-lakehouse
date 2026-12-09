
    
    select
      count(*) as failures,
      count(*) != 0 as should_warn,
      count(*) != 0 as should_error
    from (
      
    
  
    
    



select surge_multiplier
from "lakehouse"."main"."fct_zone_surge_features"
where surge_multiplier is null



  
  
      
    ) dbt_internal_test