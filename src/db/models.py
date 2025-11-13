# src/db/models.py
from sqlalchemy import create_engine, Column, Integer, String, Float, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

Base = declarative_base()

class CustomerProfile(Base):
    __tablename__ = 'customer_profiles'
    id = Column(Integer, primary_key=True, autoincrement=True)
    raw = Column(JSON)  # store original row

def get_engine(sqlite_path='sqlite:///data/emi_db.sqlite'):
    return create_engine(sqlite_path, echo=False)

def create_db(engine):
    Base.metadata.create_all(engine)

if __name__ == '__main__':
    engine = get_engine()
    create_db(engine)
    print('DB created')