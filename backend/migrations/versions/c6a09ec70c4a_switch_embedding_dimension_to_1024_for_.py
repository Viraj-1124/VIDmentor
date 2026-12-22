"""switch embedding dimension to 1024 for bge m3

Revision ID: c6a09ec70c4a
Revises: 7bdb315fa7a6
Create Date: 2026-12-22 17:12:52.133392

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c6a09ec70c4a'
down_revision: Union[str, Sequence[str], None] = '7bdb315fa7a6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None




def upgrade() -> None:

    # Remove old Gemini-generated knowledge data.

    op.execute("DELETE FROM transcript_chunks")

    op.execute("DELETE FROM knowledge_indexes")

    # Update vector dimensions.

    op.execute("""
        ALTER TABLE transcript_chunks
        ALTER COLUMN embedding
        TYPE vector(1024)
    """)


def downgrade() -> None:

    # BGE-M3 embeddings cannot be reused with Gemini.

    op.execute("DELETE FROM transcript_chunks")

    op.execute("DELETE FROM knowledge_indexes")

    op.execute("""
        ALTER TABLE transcript_chunks
        ALTER COLUMN embedding
        TYPE vector(768)
    """)