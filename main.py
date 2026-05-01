from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal
from fastapi.middleware.cors import CORSMiddleware
import jwt
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jwt.exceptions import InvalidTokenError
from pydantic import BaseModel, Field
from pwdlib import PasswordHash
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address


# --- Security Configuration ---

# To generate your own secret key, run:
# python -c "import secrets; print(secrets.token_hex(32))"
SECRET_KEY = "09d25e094faa6ca2556c818166b7a9563b93f7099f6f0f4caa6cf63b88e8d3e7"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

password_hash = PasswordHash.recommended()
DUMMY_HASH = password_hash.hash("dummypassword")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
limiter = Limiter(key_func=get_remote_address)


# --- App ---

app = FastAPI(title="Secure Bookstore API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
# Configure CORS to allow only your frontend origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


# --- Models ---

Role = Literal["user", "admin"]


class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    username: str | None = None


class User(BaseModel):
    username: str
    email: str | None = None
    full_name: str | None = None
    disabled: bool = False
    role: Role = "user"


class UserInDB(User):
    hashed_password: str


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=8, max_length=128)
    email: str | None = None
    full_name: str | None = None


class UserPublic(BaseModel):
    username: str
    email: str | None = None
    full_name: str | None = None
    disabled: bool = False
    role: Role = "user"


class BookCreate(BaseModel):
    # Title must be between 1 and 200 characters
    title: str = Field(min_length=1, max_length=200)
    # Author must be between 1 and 100 characters
    author: str = Field(min_length=1, max_length=100)
    # Year must be a realistic value
    year: int = Field(ge=1000, le=2026)
    # Optional 13-digit ISBN, validated with a regex pattern
    isbn: str | None = Field(default=None, pattern=r"^\d{13}$")


class BookResponse(BookCreate):
    id: int


# --- In-Memory Databases ---

fake_users_db: dict[str, dict] = {
    "johndoe": {
        "username": "johndoe",
        "full_name": "John Doe",
        "email": "johndoe@example.com",
        "hashed_password": password_hash.hash("secret"),
        "disabled": False,
        "role": "admin",
    },
    "janedoe": {
        "username": "janedoe",
        "full_name": "Jane Doe",
        "email": "janedoe@example.com",
        "hashed_password": password_hash.hash("secret"),
        "disabled": False,
        "role": "user",
    },
}

books_db: list[BookResponse] = [
    BookResponse(
        id=1,
        title="The Great Gatsby",
        author="F. Scott Fitzgerald",
        year=1925,
        isbn=None,
    ),
    BookResponse(
        id=2,
        title="To Kill a Mockingbird",
        author="Harper Lee",
        year=1960,
        isbn=None,
    ),
]

next_book_id = 3


# --- Helper Functions ---


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return password_hash.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    return password_hash.hash(password)


def get_user(db: dict[str, dict], username: str) -> UserInDB | None:
    user_dict = db.get(username)
    if user_dict is None:
        return None
    return UserInDB(**user_dict)


def authenticate_user(
    db: dict[str, dict],
    username: str,
    password: str,
) -> UserInDB | None:
    user = get_user(db, username)
    if user is None:
        verify_password(password, DUMMY_HASH)
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user


def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


# --- Dependencies ---


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
) -> UserInDB:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str | None = payload.get("sub")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username)
    except InvalidTokenError as exc:
        raise credentials_exception from exc

    user = get_user(fake_users_db, token_data.username or "")
    if user is None:
        raise credentials_exception
    return user


async def get_current_active_user(
    current_user: Annotated[UserInDB, Depends(get_current_user)],
) -> UserInDB:
    if current_user.disabled:
        raise HTTPException(status_code=400, detail="Inactive user")
    return current_user


def require_role(*allowed_roles: Role):
    async def role_checker(
        current_user: Annotated[UserInDB, Depends(get_current_active_user)],
    ) -> UserInDB:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to perform this action",
            )
        return current_user

    return role_checker


# --- Auth Endpoints ---


@app.post("/token", response_model=Token)
@limiter.limit("5/minute")
async def login_for_access_token(
    request: Request,
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
) -> Token:
    user = authenticate_user(fake_users_db, form_data.username, form_data.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(data={"sub": user.username})
    return Token(access_token=access_token, token_type="bearer")


@app.post("/register", response_model=UserPublic, status_code=status.HTTP_201_CREATED)
async def register_user(user: UserCreate) -> UserPublic:
    if user.username in fake_users_db:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already exists",
        )

    fake_users_db[user.username] = {
        "username": user.username,
        "full_name": user.full_name,
        "email": user.email,
        "hashed_password": get_password_hash(user.password),
        "disabled": False,
        "role": "user",
    }
    return UserPublic(**fake_users_db[user.username])


# --- Book Endpoints ---


@app.get("/books", response_model=list[BookResponse])
async def list_books(
    current_user: Annotated[UserInDB, Depends(get_current_active_user)],
) -> list[BookResponse]:
    return books_db


@app.post("/books", response_model=BookResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("30/minute")
async def create_book(
    request: Request,
    book: BookCreate,
    current_user: Annotated[UserInDB, Depends(require_role("admin"))],
) -> BookResponse:
    global next_book_id

    new_book = BookResponse(id=next_book_id, **book.model_dump())
    books_db.append(new_book)
    next_book_id += 1
    return new_book


@app.delete("/books/{book_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_book(
    book_id: int,
    current_user: Annotated[UserInDB, Depends(require_role("admin"))],
) -> None:
    for index, book in enumerate(books_db):
        if book.id == book_id:
            books_db.pop(index)
            return

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Book not found",
    )
