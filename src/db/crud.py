# src/db/crud.py
from sqlalchemy.orm import sessionmaker
from .models import get_engine, CustomerProfile, create_db

engine = get_engine()
Session = sessionmaker(bind=engine)
create_db(engine)

def insert_profile(raw_dict):
    s = Session()
    obj = CustomerProfile(raw=raw_dict)
    s.add(obj)
    s.commit()
    s.refresh(obj)
    s.close()
    return obj.id

def get_profile(id):
    s = Session()
    obj = s.query(CustomerProfile).filter(CustomerProfile.id==id).first()
    s.close()
    return obj

def list_profiles(limit=100):
    s = Session()
    objs = s.query(CustomerProfile).limit(limit).all()
    s.close()
    return objs

def update_profile(id, raw_dict):
    s = Session()
    obj = s.query(CustomerProfile).filter(CustomerProfile.id==id).first()
    if obj:
        obj.raw = raw_dict
        s.commit()
    s.close()
    return obj

def delete_profile(id):
    s = Session()
    obj = s.query(CustomerProfile).filter(CustomerProfile.id==id).first()
    if obj:
        s.delete(obj)
        s.commit()
    s.close()
    return True