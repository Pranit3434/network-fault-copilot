from pydantic import BaseModel, Field


class FaultRequest(BaseModel):
    link_id: int
    fault_type : str
    duration_ticks: int = Field(default=30 , ge=1,le=500)