
    
    select
      count(*) as failures,
      count(*) != 0 as should_warn,
      count(*) != 0 as should_error
    from (
      
    
  
    
    



select event_time_ist
from "lakehouse"."main"."stg_bengaluru_traffic"
where event_time_ist is null



  
  
      
    ) dbt_internal_test