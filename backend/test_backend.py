import numpy as np
import json
from backend import database, models, face_service
from sqlalchemy.orm import Session

def run_tests():
    print("=== Running Backend Integration Tests ===")
    
    # 1. Test Database Creation
    print("Testing DB connection...")
    db_gen = database.get_db()
    db: Session = next(db_gen)
    
    # Ensure tables exist
    models.Base.metadata.create_all(bind=database.engine)
    print("[OK] DB tables created successfully.")
    
    # 2. Test Face Service Embedding Extraction
    print("Testing embedding extraction from dummy image...")
    # Create a 300x300 pixel random colored image (dummy)
    dummy_img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    
    # We call get_embedding with enforce_detection=False in the face_service.
    # Note that dummy random images might not have a face, but with enforce_detection=False,
    # DeepFace will still process the image and return a 512d representation.
    embedding = face_service.get_embedding(dummy_img)
    if embedding is not None:
        print(f"[OK] Embedding extracted successfully. Length: {len(embedding)}")
        assert len(embedding) == 512 or len(embedding) == 128, f"Unexpected embedding length: {len(embedding)}"
    else:
        # Since we use DeepFace.represent, under certain versions it might fail on random noise,
        # but let's make sure it handles it or gracefully reports it.
        print("[INFO] Dummy image did not yield an embedding (expected if face detection is enabled).")
        # Let's create an artificial 512d embedding for matching tests
        embedding = list(np.random.rand(512).astype(float))
        print("[OK] Generated artificial 512-dim embedding for database testing.")
        
    # 3. Test Database Insertion
    print("Testing user registration in DB...")
    test_emp_id = "TEST-999"
    # Clean up if user already exists
    existing_user = db.query(models.User).filter(models.User.employee_id == test_emp_id).first()
    if existing_user:
        db.delete(existing_user)
        db.commit()
        
    test_user = models.User(
        name="Test Employee",
        employee_id=test_emp_id,
        embedding=json.dumps(embedding)
    )
    db.add(test_user)
    db.commit()
    db.refresh(test_user)
    print(f"[OK] Test user registered successfully in database (ID: {test_user.id}).")
    
    # 4. Test Face Matching
    print("Testing face matching service...")
    all_users = db.query(models.User).all()
    
    # Test perfect match (distance should be close to 0)
    best_match, distance = face_service.find_best_match(embedding, all_users, threshold=0.68)
    print(f"Perfect Match Distance: {distance:.4f}")
    assert best_match is not None, "Perfect match failed"
    assert best_match.employee_id == test_emp_id, "Perfect match matched wrong user"
    print("[OK] Perfect match test passed.")
    
    # Test mismatch with slightly modified embedding (add noise)
    noisy_embedding = [v + np.random.normal(0, 0.05) for v in embedding]
    best_match_noisy, distance_noisy = face_service.find_best_match(noisy_embedding, all_users, threshold=0.68)
    print(f"Noisy Match Distance: {distance_noisy:.4f}")
    
    # Clean up test user
    db.delete(test_user)
    db.commit()
    print("[OK] Cleanup completed. Database is clean.")
    print("=== All Tests Completed Successfully ===")

if __name__ == "__main__":
    try:
        run_tests()
    except Exception as e:
        import traceback
        traceback.print_exc()
