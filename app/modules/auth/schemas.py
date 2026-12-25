from pydantic import BaseModel, Field, ConfigDict


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[\w.@+-]+$")
    password: str = Field(min_length=8, max_length=128)


class AuthUser(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    display_name: str = Field(serialization_alias="displayName")


class AuthResponse(BaseModel):
    user: AuthUser
