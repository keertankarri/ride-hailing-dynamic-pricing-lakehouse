
    
    select
      count(*) as failures,
      count(*) != 0 as should_warn,
      count(*) != 0 as should_error
    from (
      
    
  
    
    



select speed_ratio
from "lakehouse"."main"."stg_bengaluru_traffic"
where speed_ratio is null



  
  
      
    ) dbt_internal_test