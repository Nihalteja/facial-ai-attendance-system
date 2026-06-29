import datetime
from pydantic import BaseModel, ConfigDict

class UserBase(BaseModel):
    name: str
    employee_id: str

class UserCreate(UserBase):
    pass

class UserResponse(UserBase):
    id: int
    registered_at: datetime.datetime

    model_config = ConfigDict(from_attributes=True)

class AttendanceLogResponse(BaseModel):
    id: int
    user_id: int
    timestamp: datetime.datetime
    status: str
    user: UserResponse

    model_config = ConfigDict(from_attributes=True)
